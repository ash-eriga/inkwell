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
use inkwell_cuda::{
    exl3, inkling as ink, kernels, sys, CudaEvent, CudaStream, DeviceSlice, PinnedBlock, PinnedRing,
};
use inkwell_pager::{ExpertLayout, Pager};
use inkwell_st::ModelDir;
use inkwell_tokenizer::{PreTok, Tokenizer};

/// Greedy decode attention scale: 1/sqrt(128).
const ATTN_SCALE: f32 = 0.088_388_35;

// -- temporary host-side profile counters (INKWELL_HOST_PROF=1) ------------
use std::time::Instant;

static PROF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static T_MIX: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static T_CTRL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static T_ATTN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static T_WO: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static T_FFN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static T_ROUTE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static T_MOE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static T_HEAD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

// GPU-timeline counters (INKWELL_GPU_PROF=1): event-elapsed microseconds per
// segment, including stream-idle gaps, accumulated since process start.
static PROF_GPU: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

// Fused multi-expert MoE decode kernels (kernels/inkling/inkling_moe.cu).
// Linked from the kernel static lib; declared here so the engine can launch
// them without touching the shared launcher crates. `INKWELL_NO_FUSED=1`
// falls back to the per-expert chain.
/// Device-side expert pager, on by default: the resolve+stage kernels own
/// slot placement on the compute stream inside the visit graph, replacing
/// the host pump (whose compute-stream descriptor updates raced the side
/// stream's fills). `INKWELL_NO_DEV_PAGER=1` falls back to the legacy host
/// pump. The pending-fill pipeline is described at `pump_experts`.
static DEV_PAGER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

fn dev_pager() -> bool {
    *DEV_PAGER.get_or_init(|| inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().expert_policy.dev_pager))
}

/// True when the fused device-pager path owns the pool: per-layer regions,
/// in-stream fill kernels, no host pump. The legacy chain (`INKWELL_NO_FUSED`
/// =1) keeps the uniform global pool and the host pump, which address slots
/// globally with the uniform stride.
fn fused_dev_pager() -> bool {
    dev_pager() && FUSED_MOE.load(std::sync::atomic::Ordering::Relaxed)
}

static FUSED_MOE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
/// master 2127b21's CH2 nopless cubin module is loaded and self-tested
static CH2_MOE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

unsafe extern "C" {
    fn inkwell_rms2cat(
        rows: *const *const f32,
        pack: *mut f32,
        npairs2: i32,
        n: i32,
        stream: sys::cudaStream_t,
    );
    fn inkwell_conv_post(
        x_in: *const f32,
        state: *mut f32,
        w: *const f32,
        res: *const f32,
        scale: f32,
        out: *mut f32,
        n: i32,
        stream: sys::cudaStream_t,
    );
    fn inkwell_moe_gather2(
        ids: *const i32,
        rows_tab: *const u64,
        rows: *mut u64,
        rates_tab: *const u8,
        rates: *mut u8,
        mdescs: *mut u64,
        stream: sys::cudaStream_t,
    );
    fn inkwell_exl3_dp_resolve(
        ids: *const i32,
        tag: *mut i32,
        cnt: *mut i32,
        map: *mut i32,
        miss: *mut i32,
        nslots: i32,
        slot_base: i32,
        key_base: i32,
        ring: i32,
        pctl: *mut i32,
        hm: *mut u64,
        stream: sys::cudaStream_t,
    );
    fn inkwell_exl3_dp_fill(
        rtab: *const u64,
        ids: *const i32,
        mm: *const i32,
        tag: *mut i32,
        pctl: *mut i32,
        cache: *mut u8,
        region_off: u64,
        slot_stride: u64,
        bytes_tab: *const u64,
        fill_bytes: *mut u64,
        key_base: i32,
        slot_base: i32,
        parts: i32,
        ring: i32,
        stream: sys::cudaStream_t,
    );
    fn inkwell_exl3_dp_stage(
        rtab: *const u64,
        ids: *const i32,
        mm: *const i32,
        rows: *mut u64,
        mdescs: *mut u64,
        cache: *mut u8,
        region_off: u64,
        slot_stride: u64,
        slot_base: i32,
        ring: i32,
        stream: sys::cudaStream_t,
    );
    fn inkwell_inkling_moe_had_in(
        x: *const f32,
        xrstride: i64,
        suh_rows: *const u64,
        xh: *mut f32,
        k: i32,
        n_rows: i32,
        stream: sys::cudaStream_t,
    );
    fn inkwell_inkling_moe_had_out(
        t: *const f32,
        svh_rows: *const u64,
        y: *mut f32,
        yrstride: i64,
        n: i32,
        nky: i32,
        n_rows: i32,
        stream: sys::cudaStream_t,
    );
    fn inkwell_inkling_moe_had_out_zs(
        t: *const f32,
        svh_rows: *const u64,
        y: *mut f32,
        yrstride: i64,
        n: i32,
        nky: i32,
        zrows: i32,
        n_rows: i32,
        stream: sys::cudaStream_t,
    );
    fn inkwell_inkling_moe_gemv_ch2_gu(
        mdescs: *const u64,
        ids: *const i32,
        xh: *const f32,
        gu: *mut f32,
        stream: sys::cudaStream_t,
    ) -> i32;
    fn inkwell_inkling_moe_gemv_ch2_dn(
        mdescs: *const u64,
        ids: *const i32,
        hid: *const f32,
        dn: *mut f32,
        stream: sys::cudaStream_t,
    ) -> i32;
    fn inkwell_moe_ch2_init() -> i32;
    fn inkwell_aux_init() -> i32;
    fn inkwell_inkling_moe_gemv(
        trel_rows: *const u64,
        xh: *const f32,
        t: *mut f32,
        tk: i32,
        tn: i32,
        rates: *const u8,
        nky: i32,
        n_rows: i32,
        np: i32,
        stream: sys::cudaStream_t,
    );
    fn inkwell_inkling_moe_gemv_s(
        trel_rows: *const u64,
        xh: *const f32,
        t: *mut f32,
        tk: i32,
        tn: i32,
        rates: *const u8,
        nky: i32,
        n_rows: i32,
        stream: sys::cudaStream_t,
    );
}
static G_CTRL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static G_ATTN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static G_ROUTE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static G_MOE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static G_MOE_GU: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static G_MOE_DN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static G_MOE_WS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static G_FUSED_VISITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static G_CHAIN_VISITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// GPU-event milliseconds to accumulated microseconds, saturating.
#[expect(
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    reason = "CUDA elapsed times are finite, non-negative, and far below 2^53"
)]
fn ms_us(ms: f32) -> u64 {
    (ms.max(0.0) * 1000.0) as u64
}

fn acc(c: &std::sync::atomic::AtomicU64, start: Instant) {
    if PROF.load(std::sync::atomic::Ordering::Relaxed) {
        let us = u64::try_from(start.elapsed().as_nanos() / 1_000).unwrap_or(u64::MAX);
        c.fetch_add(us, std::sync::atomic::Ordering::Relaxed);
    }
}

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

/// Element-based sub-range (`DeviceSlice::range` takes bytes).
fn erng(d: &DeviceSlice, elem_off: usize, elems: usize) -> DeviceSlice {
    d.range(elem_off * 4, elems * 4)
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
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
        let hin_t = md
            .tensor(&format!("{base}.suh"))
            .ok_or_else(|| Error::Format(format!("missing tensor {base}.suh")))?;
        let hout_t = md
            .tensor(&format!("{base}.svh"))
            .ok_or_else(|| Error::Format(format!("missing tensor {base}.svh")))?;
        let b = md.data(t)?;
        let trel = up.upload(b)?;
        let b = md.data(hin_t)?;
        let suh = up.upload(b)?;
        let b = md.data(hout_t)?;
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
    let json = dir.join("tokenizer.json");
    if json.try_exists()? {
        return Tokenizer::from_hf_json(&json, None)
            .map_err(|e| Error::Format(format!("tokenizer: {e}")));
    }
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

/// One expert projection's shape: `k` inputs, `n` outputs, trellis rate and
/// the gemv k-split.
#[derive(Debug, Clone, Copy)]
struct ProjGeom {
    k: usize,
    n: usize,
    rate: exl3::Rate,
    nky: usize,
}

impl ProjGeom {
    fn trel_bytes(&self) -> usize {
        (self.k / 16) * (self.n / 16) * self.rate.words() * 4
    }
}

/// Byte layout of one expert blob, identical in the pinned host copy and in
/// a pool slot: `[gate.trel|gate.suh|gate.svh|up.trel|up.suh|up.svh|down.…]`.
/// Rates can differ per expert within a layer (mixed-bitrate down proj), so
/// geometry is per expert, not per layer.
#[derive(Debug, Clone, Copy)]
struct ExpertGeom {
    gate: ProjGeom,
    up: ProjGeom,
    down: ProjGeom,
    /// byte offsets of `[gate.trel, gate.suh, gate.svh, up.trel, up.suh,
    /// up.svh, down.trel, down.suh, down.svh]`
    off: [usize; 9],
    /// byte offset of the down projection (gate|up prefix length)
    down_off: usize,
    /// byte offset of this expert's blob inside its layer's pinned host blob
    host_off: usize,
    /// total blob bytes
    bytes: usize,
}

impl ExpertGeom {
    fn suh_bytes(p: &ProjGeom) -> usize {
        p.k * 2
    }
    fn svh_bytes(p: &ProjGeom) -> usize {
        p.n * 2
    }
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
    /// per-layer router gate, packed [128][1152 pairs]
    gate_inp: PackedW,
    attn_post: Vec<f32>,
    ffn_post: Vec<f32>,
    /// device copy of `gate_bias` for the fused router
    gate_bias_dev: DeviceSlice,
    /// device copies for the fused `attn_qkvr_prep` kernel
    k_conv_dev: DeviceSlice,   // [4096] taps
    v_conv_dev: DeviceSlice,   // [4096]
    q_clip_dev: DeviceSlice,   // [3072] per-channel clip scales
    rel_clip_dev: DeviceSlice, // [384]
    sink_bf16: DeviceSlice,    // [24][2304] raw bf16 sink weights
    rel_bf16: DeviceSlice,     // [1024][16] raw bf16, dist-major
}

/// All model weights.
struct Ws {
    exl3: Vec<[Exl3W; 6]>, // per layer: wq wk wv rel wo gate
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
    /// One packed f32 device blob of the host-side glue weights the decode
    /// chain reads per visit (device-resident norms, conv taps, mix queries).
    /// Layout, in f32 units: per layer `l` at `l * LAYER_STRIDE`:
    /// `[attn_post 4*2304 | ffn_post 4*2304 | ffn_norm | q_inp_norm |
    /// k_inp_norm | v_inp_norm | attn_norm | attn_query 3*2304 | ffn_query]`,
    /// then the tail at `NL * LAYER_STRIDE`: `[out_norm | output_query |
    /// tok_norm | msg_query 4*NL']` (NL' = 48 msg rows).
    glue_dev: DeviceSlice,
}

/// f32 stride of one layer's block in [`Ws::glue_dev`].
const GLUE_LAYER_STRIDE: usize = 2304 * 17;
/// Inkling-2-Mini layer count (the visit count is 2x this).
const GLUE_N_LAYER: usize = 24;
/// f32 offset of the tail block in [`Ws::glue_dev`].
const GLUE_TAIL: usize = GLUE_N_LAYER * GLUE_LAYER_STRIDE;

#[allow(clippy::unused_self, reason = "the glue accessors read as methods at every call site")]
impl Ws {
    fn g_attn_post(&self, l: usize) -> (usize, usize) {
        (l * GLUE_LAYER_STRIDE, 4 * 2304)
    }
    fn g_ffn_post(&self, l: usize) -> (usize, usize) {
        (l * GLUE_LAYER_STRIDE + 4 * 2304, 4 * 2304)
    }
    fn g_ffn_norm(&self, l: usize) -> (usize, usize) {
        (l * GLUE_LAYER_STRIDE + 8 * 2304, 2304)
    }
    fn g_q_inp(&self, l: usize) -> (usize, usize) {
        (l * GLUE_LAYER_STRIDE + 9 * 2304, 2304)
    }
    fn g_k_inp(&self, l: usize) -> (usize, usize) {
        (l * GLUE_LAYER_STRIDE + 10 * 2304, 2304)
    }
    fn g_v_inp(&self, l: usize) -> (usize, usize) {
        (l * GLUE_LAYER_STRIDE + 11 * 2304, 2304)
    }
    fn g_attn_norm(&self, l: usize) -> (usize, usize) {
        (l * GLUE_LAYER_STRIDE + 12 * 2304, 2304)
    }
    fn g_attn_query(&self, l: usize) -> (usize, usize) {
        (l * GLUE_LAYER_STRIDE + 13 * 2304, 3 * 2304)
    }
    fn g_ffn_query(&self, l: usize) -> (usize, usize) {
        (l * GLUE_LAYER_STRIDE + 16 * 2304, 2304)
    }
    fn g_out_norm(&self) -> (usize, usize) {
        (GLUE_TAIL, 2304)
    }
    fn g_output_query(&self) -> (usize, usize) {
        (GLUE_TAIL + 2304, 2304)
    }
    fn g_msg_query(&self, row: usize) -> (usize, usize) {
        (GLUE_TAIL + 3 * 2304 + row * 2304, 2304)
    }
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

/// Fixed pinned staging offsets (bytes). Per-visit host->device values are
/// written here before a segment graph launches; the graphs' memcpy nodes
/// read these fixed addresses, so captured work never bakes per-token
/// pointers. D2H outputs land here too. One staging set is safe: every
/// segment ends in a device->host copy and a stream sync, so the previous
/// segment's reads have drained before the next write.
const ST_IN0: usize = 0;
const ST_IN1: usize = ST_IN0 + 9216;
const ST_IN2: usize = ST_IN1 + 9216;
const ST_PACK1: usize = ST_IN2 + 9216;
const ST_PACK2: usize = ST_PACK1 + 3 * 4608 * 4;
const ST_TAU: usize = ST_PACK2 + 4608 * 4;
const ST_NKV: usize = ST_TAU + 4;
const ST_FCUR: usize = ST_NKV + 4;
const ST_WO: usize = ST_FCUR + 9216;
const ST_G3: usize = ST_WO + 9216;
const ST_G3F: usize = ST_G3 + 3 * 4608 * 4;
const ST_ROUTE: usize = ST_G3F + 4608 * 4;
const ST_ARG: usize = ST_ROUTE + 64;
const ST_HIN: usize = ST_ARG + 8;
const ST_SLOTS: usize = ST_HIN + 9216;
const ST_RATES: usize = ST_SLOTS + 576;
const ST_KVOFF: usize = ST_RATES + 48;
// mix row tables for the full-visit graph: 2 x (9 pointers + count) per
// visit index. One slot per visit: the tables change from visit to visit,
// and the host runs ahead of the async H2D, so a shared slot would let
// visit v's copy read visit v+k's rows (ST_NKV/ST_TAU/ST_KVOFF are
// constant within a token and safe to share).
const ST_MIX: usize = ST_KVOFF + 4;
const ST_MIX_SLICE: usize = 168;
const ST_SIZE: usize = ST_MIX + 48 * ST_MIX_SLICE;
// per-visit scalar slices for the whole-token graph (tau | nkv | kvoff):
// the token graph's 48 H2D scalar nodes all read pinned staging at
// execution, so they cannot share the single ST_TAU/ST_NKV/ST_KVOFF slots
// the per-visit graphs rewrite between launches
const ST_VSCALAR: usize = ST_SIZE;
const ST_VSLICE: usize = 16;
const ST_TOTSIZE: usize = ST_VSCALAR + 48 * ST_VSLICE;

/// The fixed pinned staging buffer behind [`ST_SIZE`].
struct Stage {
    ptr: *mut u8,
}

impl Stage {
    /// # Safety
    /// `ptr` must be `ST_TOTSIZE` bytes of live pinned host memory.
    unsafe fn new(ptr: *mut u8) -> Self {
        Self { ptr }
    }

    fn write_f32(&self, off: usize, v: &[f32]) {
        // SAFETY: offsets are compile-time constants inside ST_SIZE; each
        // write's length matches the region reserved for it.
        unsafe {
            std::ptr::copy_nonoverlapping(v.as_ptr().cast::<u8>(), self.ptr.add(off), v.len() * 4);
        }
    }

    fn write_u32(&self, off: usize, v: u32) {
        // SAFETY: fixed offset inside ST_SIZE.
        unsafe {
            (self.ptr.add(off)).cast::<u32>().write_unaligned(v);
        }
    }

    /// Write the fused expert base pointers (`u64` per expert).
    fn write_u64s(&self, off: usize, v: &[u64]) {
        // SAFETY: fixed offset inside ST_SIZE; the region is 8*v.len() bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(v.as_ptr().cast::<u8>(), self.ptr.add(off), v.len() * 8);
        }
    }

    /// Write raw bytes (the fused per-row rate pairs).
    fn write_bytes(&self, off: usize, v: &[u8]) {
        // SAFETY: fixed offset inside ST_SIZE; ST_RATES reserves v.len() bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(v.as_ptr(), self.ptr.add(off), v.len());
        }
    }

    fn read_f32(&self, off: usize, n: usize) -> Vec<f32> {
        // SAFETY: fixed offsets inside ST_SIZE, read after the segment sync.
        // The staging allocation is 256-byte aligned and every staging offset
        // is 4-byte aligned, so the f32 cast is well defined.
        #[allow(clippy::cast_ptr_alignment)]
        unsafe {
            std::slice::from_raw_parts(self.ptr.add(off).cast::<f32>(), n).to_vec()
        }
    }

    fn src(&self, off: usize) -> *const u8 {
        // SAFETY: offset arithmetic within the pinned allocation.
        unsafe { self.ptr.add(off) }
    }

    fn dst(&self, off: usize) -> *mut u8 {
        // SAFETY: offset arithmetic within the pinned allocation; the target
        // region is written by a D2H node of the owning segment.
        unsafe { self.ptr.add(off) }
    }
}

unsafe impl Send for Stage {}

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
    qkvr_proj: DeviceSlice, // [5*3072]: Q | pad | R | K | V raw gemv outputs
    qkvr_out: DeviceSlice,  // [5504 + 24*nkv]: clipped q/k/v/r + score bias
    tau_dev: DeviceSlice,   // [1] f32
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
    head_ctr: DeviceSlice, // [4096] i32 sf_ch2 split-k counters for the unembed
    gate_all: DeviceSlice, // [192] ctrl gates
    g3: DeviceSlice,       // [6912] gain/forget raw
    route_out: DeviceSlice, // [16] router: 8 weights | 8 ids (i32 bits)
    arg_id: DeviceSlice,   // [1] head argmax id
    arg_val: DeviceSlice,  // [1] head argmax value
    xh_me: DeviceSlice,    // [16][2304] fused MoE had_in outputs
    slots_dev: DeviceSlice, // [72] u64 fused MoE per-row weight/scale pointers
    rates_dev: DeviceSlice, // [24] (u8 ka, u8 halfk) fused MoE per-row rates
    moe_descs: DeviceSlice, // [3][128][4] u64 master-format expert desc tables (gate|up|down)
    cur: DeviceSlice,       // [2304] device residual state
    fcur: DeviceSlice,      // [2304] FFN mix / ctrl target
    prelude: DeviceSlice,   // [2304] residual snapshot at loop entry
    bank: DeviceSlice,      // [32][2304] device block ring
    bank_outs: DeviceSlice, // [6][2304] per-loop-pass frozen residual
    msgs: DeviceSlice,      // [4][2304] loop-pass mixed messages
    dense_ws: DeviceSlice,  // fused dense-projection scratch: per projection
                            // [xh: k][t: 8n][ctr: 512] (5 attn + wo)
}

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
    kv_cap: Vec<usize>,
    kv_k: Vec<DeviceSlice>,
    kv_v: Vec<DeviceSlice>,
    /// per-slot device conv state for the fused prep: K triplets at 0,
    /// V triplets at 3*1024 (channel-major oldest/mid/newest)
    kv_conv: Vec<DeviceSlice>,
    sc: Box<Scratch>,
    loopcd: Option<LoopCd>,
    /// per-slot device conv triplets for the attn-post / ffn-post regions
    conv_a: Vec<DeviceSlice>,
    conv_f: Vec<DeviceSlice>,
    tokenizer: Tokenizer,
    eos: u32,
    pos: u32,
    /// device argmax of the last greedy step
    greedy_id: u32,
    /// token-mode scalar array: per visit tau | nkv | kvoff, uploaded once
    /// per token; the graph's kernels dereference their visit's slice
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
    /// Whole-token graph executables, indexed as [no head, greedy head].
    token_exec: [Option<sys::cudaGraphExec_t>; 2],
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
    }
}

#[cfg(test)]
mod phase20b_tests {
    use super::*;

    #[test]
    fn shared_swa_requires_unmodified_inputs_with_equal_weights() {
        assert!(shared_swa_input(Some([1; 3])));
        assert!(!shared_swa_input(None));
        assert!(!shared_swa_input(None));
        assert!(!shared_swa_input(Some([1, 2, 1])));
        assert!(!shared_swa_input(Some([1, 1, 2])));
    }

    #[test]
    fn token_staging_covers_each_visit_without_overlap() {
        let arena = std::hint::black_box(ST_TOTSIZE);
        let mix = ST_MIX..ST_MIX + 48 * ST_MIX_SLICE;
        let scalars = ST_VSCALAR..ST_VSCALAR + 48 * ST_VSLICE;
        assert_eq!(mix.end, scalars.start);
        assert_eq!(scalars.end, arena);
        for v in 0..48 {
            assert!(mix.contains(&(mix.start + v * ST_MIX_SLICE)));
            assert!(scalars.contains(&(scalars.start + v * ST_VSLICE)));
        }
    }
}

fn shared_swa_input(eligible: Option<[usize; 3]>) -> bool {
    let Some(weights) = eligible else { return false };
     weights[0] == weights[1] && weights[0] == weights[2]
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
        inkwell_core::runtime_config::RuntimeConfig::global()?;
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
        let stream = CudaStream::new()?;
        // eager CH2 module init: the selftest allocates and synchronizes,
        // which is illegal inside the per-visit graph captures later
        CH2_MOE.store(unsafe { inkwell_moe_ch2_init() } == 1, std::sync::atomic::Ordering::Relaxed);
        // eager aux module init (decode mix + rmsnorm_mul3 nvcc kernels)
        unsafe { inkwell_aux_init() };
        let mut up = Up::new(CudaStream::new()?)?;
        let md = ModelDir::open(dir)?;
        if md.experts.is_empty() {
            return Err(Error::Format("no EXL3 experts classified in model dir".into()));
        }

        // ---- dense EXL3 weights
        let mut exl3 = Vec::with_capacity(cfg.n_layer as usize);
        for il in 0..cfg.n_layer {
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

        // ---- KV caches (F16): one slot per visit
        let (_, kv_k, kv_v, kv_cap, kv_bytes) = build_kv(&cfg, max_ctx)?;
        let kv_conv = (0..kv_k.len())
            .map(|_| alloc_f32(6 * 1024))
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

        let sc = Self::alloc_scratch(max_ctx.max(cfg.swa as usize))?;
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
                cfg: contrast, rows: 0, snapshot: alloc_f32(33 * 2304)?,
                logits: alloc_f32(201_088)?, weight: alloc_f32(1)?, mask,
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
        let pool = ExpertPool::load(&md)?;
        // everything is copied into pinned/device memory now; drop the mmap
        // page cache in one pass so decode never reclaims against it
        drop_shard_cache(dir);
        let pool_cache_bytes = pool.cache.len();
        let pool_host_bytes = pool.total_host_bytes();

        let conv_a = (0..cfg.n_visits() as usize)
            .map(|_| alloc_f32(3 * 2304))
            .collect::<Result<Vec<_>>>()?;
        let conv_f = (0..cfg.n_visits() as usize)
            .map(|_| alloc_f32(3 * 2304))
            .collect::<Result<Vec<_>>>()?;
        let visits_vec: Vec<(u32, u32)> = cfg.visits().collect();

        let eng = Self {
            cfg,
            loopcd,
            stream,
            up,
            down: PinnedRing::new(64 << 20, 8 << 20)?,
            ws,
            pool,
            stage: unsafe { Stage::new(sys::malloc_host(ST_TOTSIZE)?.cast::<u8>()) },
            segs: std::collections::HashMap::new(),
            nkv_dev: alloc_i32(1)?,
            kvoff_dev: alloc_i32(1)?,
            mix_dev: alloc_bytes(48 * 168)?,
            tok_dev: alloc_f32(48 * 4)?,
            max_ctx,
            kv_cap,
            kv_k,
            kv_v,
            kv_conv,
            sc,
            conv_a,
            conv_f,
            tokenizer,
            eos,
            pos: 0,
            greedy_id: 0,
            route_pin: pin_host_uninit(128 * 64)?,
            route_ev: (0..128).map(|_| CudaEvent::dependency()).collect::<Result<Vec<_>>>()?,
            route_q: std::collections::VecDeque::new(),
            capturing_visit: false,
            token_exec: [None; 2],
            token_mode: false,
            token_slots: Vec::new(),
            block_slots: Vec::new(),
            prelude_slots: Vec::new(),
            bank_slots: Vec::new(),
            bank_out_ix: 0,
            bank_out_active: None,
            bank_next: 0,
            visits: visits_vec,
            vram_bytes: kv_bytes + scratch_bytes + pool_cache_bytes + loopcd_bytes,
            pinned_bytes: pool_host_bytes,
            ev_t0: CudaEvent::timing()?,
            ev_t1: CudaEvent::timing()?,
            ev_t2: CudaEvent::timing()?,
            ev_t3: CudaEvent::timing()?,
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

/// How many pool slots to allocate. Env override `INKWELL_POOL_MB` (absolute)
/// else free VRAM after the fixed allocations minus `INKWELL_POOL_RESERVE_MB`
/// (desktop margin), capped at one slot per expert.
fn pool_bytes(slot_stride: usize) -> usize {
    let n_experts: usize = 24 * 128;
    let cap = n_experts.saturating_mul(slot_stride);
    let resources = inkwell_core::runtime_config::RuntimeConfig::global().ok().map(inkwell_core::runtime_config::RuntimeConfig::resources);
    if let Some(mib) = resources.and_then(|cfg| cfg.pool_mb) {
        return (mib << 20).min(cap);
    }
    let reserve = resources.and_then(|cfg| cfg.pool_reserve_mib).unwrap_or(1024) << 20;
    let free = sys::device_info(0).map_or(0, |i| i.free_mem);
    // 90% cap: free_mem drifts (desktop spikes, internal driver pools) and a
    // failed pool alloc aborts the load
    free.saturating_sub(reserve).min(free / 10 * 9).min(cap).max(slot_stride)
}

/// Exclusive prefix sums of `v` (region base slot ids; totals stay <= 2048,
/// far below u32 wrap).
#[expect(clippy::cast_possible_truncation, reason = "slot totals <= 2048")]
fn prefix_sums(v: &[usize]) -> Vec<u32> {
    let mut out = Vec::with_capacity(v.len());
    let mut acc = 0u32;
    for &x in v {
        out.push(acc);
        acc += x as u32;
    }
    out
}

/// Allocate `bytes` of pinned host memory without copying (filled in place).
fn pin_host_uninit(bytes: usize) -> Result<DeviceSlice> {
    let ptr = sys::malloc_host(bytes.max(256))?;
    Ok(unsafe { DeviceSlice::from_raw(ptr.cast(), bytes.max(256)) })
}

/// Expert blob geometry for one expert, from its classified tensors.
fn expert_geom(e: &inkwell_st::ExpertDesc, host_off: usize) -> Result<ExpertGeom> {
    let proj = |t: &inkwell_st::Exl3Tensor| -> Result<ProjGeom> {
        let k = t.rows as usize;
        let n = t.cols as usize;
        let rate = rate_of(t.k);
        Ok(ProjGeom { k, n, rate, nky: nky_of(k) })
    };
    let gate = proj(&e.gate)?;
    let up = proj(&e.up)?;
    let down = proj(&e.down)?;
    let mut off = [0usize; 9];
    let mut cur = 0usize;
    for (i, p) in [&gate, &up, &down].into_iter().enumerate() {
        for j in 0..3 {
            off[i * 3 + j] = cur;
            cur += match j {
                0 => p.trel_bytes(),
                1 => ExpertGeom::suh_bytes(p),
                _ => ExpertGeom::svh_bytes(p),
            };
        }
    }
    let down_off = off[6];
    Ok(ExpertGeom { gate, up, down, off, down_off, host_off, bytes: cur })
}

/// The VRAM expert pool: one device arena split into per-layer regions of
/// per-layer-stride slots (a layer's slots only hold its own experts, and
/// each region's stride fits that layer's largest blob instead of the
/// global worst case), pinned host copies of every expert blob, and the
/// device pager state. In the default device-pager path, a slot is a
/// layer-private resource: the resolve kernel only searches and evicts
/// inside the routed layer's region, so hot experts of one layer can never
/// thrash another layer's residents. `INKWELL_NO_DEV_PAGER=1` (legacy host
/// pump) keeps the old uniform-stride global pool.
struct ExpertPool {
    cache: DeviceSlice,
    /// max slot stride across layers (legacy uniform stride; stats)
    slot_stride: usize,
    /// total slots across all layer regions
    n_slots: usize,
    /// per-layer region base (global slot id offset)
    base: Vec<u32>,
    /// per-layer slot count
    nsl: Vec<usize>,
    /// per-layer slot stride (bytes)
    strides: Vec<usize>,
    /// per-layer region byte offset inside `cache`
    reg_off: Vec<u64>,
    pager: Pager,
    /// device dispatch tables indexed by expert id: per layer, 128 experts
    /// x 9 blob-offset pointers (gate trel/suh/svh, up trel/suh/svh, down
    /// trel/suh/svh) and 8 rate bytes. Entries point at the pinned host
    /// blob (zero-copy) until the pager stages the expert into a VRAM slot,
    /// then at the slot. The fused kernels read them through the gather
    /// kernel, so router ids never reach the host.
    desc_rows: DeviceSlice,
    desc_rates: DeviceSlice,
    /// pinned bump buffer for async descriptor entry updates
    desc_pin: DeviceSlice,
    /// bump offset into `desc_pin` (bytes)
    desc_off: usize,
    /// device pager state: `n_slots` tag i32 (-1 free, >= 0 valid key,
    /// <= -2 pending fill), `n_keys` LFU counter i32, then 128 per-visit
    /// rings of 8 map i32 followed by 8 miss i32
    dp: DeviceSlice,
    /// per-slot pending-fill part counters (i32): the fill kernel's last
    /// part to finish flips the slot's tag
    pctl: DeviceSlice,
    /// hit/miss counters (u64[2]) maintained by the resolve kernel
    hm: DeviceSlice,
    /// blob bytes per (layer, expert) (u64), read by the fill kernel
    bytes_tab: DeviceSlice,
    /// H2D fill bytes staged by the fill kernel since load (u64)
    fill_bytes: DeviceSlice,
    /// per-layer pinned host blobs: 128 expert blobs back to back
    host: Vec<DeviceSlice>,
    geom: Vec<Box<[ExpertGeom]>>,
    /// high-priority H2D staging stream (legacy host-pump path)
    h2d: CudaStream,
    /// compute-stream gates: gate/up pieces staged, all pieces staged
    ev_gu: CudaEvent,
    ev_dn: CudaEvent,
    /// compute-stream progress gate: the fill stream waits this before
    /// overwriting slots, so a refill can never race a still-queued gemv
    /// that reads the slot it evicts (the pager has no GPU-side occupancy)
    ev_cd: CudaEvent,
    /// bytes staged H2D since load (legacy host-pump path)
    pub staged_bytes: u64,
}

impl ExpertPool {
    /// Pin every expert blob on the host and allocate the slot arena.
    ///
    /// # Errors
    /// Missing tensors, unsupported shapes, or CUDA failures.
    #[expect(clippy::too_many_lines, reason = "one linear load pipeline: classify, pin, table, upload")]
    fn load(md: &ModelDir) -> Result<Self> {
        let n_layers = 24usize;
        let mut geom: Vec<Vec<Option<ExpertGeom>>> =
            (0..n_layers).map(|_| (0..128).map(|_| None).collect()).collect();
        let mut layer_bytes = vec![0usize; n_layers];
        let mut layer_used = vec![0usize; n_layers];
        for e in &md.experts {
            let l = usize::try_from(e.layer).map_err(|_| Error::Format("expert layer".into()))?;
            let x = usize::try_from(e.expert).map_err(|_| Error::Format("expert index".into()))?;
            if l >= n_layers || x >= 128 {
                return Err(Error::Format(format!("expert {l}.{x} out of range")));
            }
            let g = expert_geom(e, layer_used[l].div_ceil(256) * 256)?;
            layer_used[l] += g.bytes;
            layer_bytes[l] = layer_bytes[l].max(g.bytes);
            geom[l][x] = Some(g);
        }
        let geom: Vec<Box<[ExpertGeom]>> = geom
            .into_iter()
            .map(|v| {
                v.into_iter()
                    .map(|g| g.ok_or_else(|| Error::Format("expert slot missing".into())))
                    .collect::<Result<Vec<_>>>()
                    .map(Vec::into_boxed_slice)
            })
            .collect::<Result<Vec<_>>>()?;
        let slot_stride = layer_bytes.iter().copied().max().unwrap_or(1).div_ceil(256) * 256;
        // per-layer regions: each layer gets a private slot set whose
        // stride fits its own largest blob; coverage is proportional to the
        // layer's total expert bytes. The device pager (default) resolves,
        // evicts and fills strictly inside the routed layer's region, so a
        // layer's hot experts can never be evicted by another layer's
        // traffic and no slot wastes space on a stride it never needs.
        // INKWELL_NO_DEV_PAGER=1 keeps the uniform global pool the legacy
        // host pump was built on.
        let (bases, nsl, strides, cache_bytes) = if fused_dev_pager() {
            let strides: Vec<usize> = layer_bytes
                .iter()
                .map(|b| b.div_ceil(256) * 256)
                .collect();
            let used_total: usize = layer_used.iter().sum::<usize>().max(1);
            let avg = strides.iter().sum::<usize>() / n_layers;
            let budget = pool_bytes(avg);
            let t_slots = budget / avg.max(1);
            let mut nsl: Vec<usize> = (0..n_layers)
                .map(|l| ((t_slots * layer_used[l]) / used_total).clamp(8, 128))
                .collect();
            // fit the budget (and the resolve kernel's shared tag array):
            // shrink the regions whose bytes dominate until it fits
            loop {
                let total: usize = nsl.iter().sum();
                let bytes: usize = nsl.iter().zip(&strides).map(|(n, s)| n * s).sum();
                if (total <= 2048 && bytes <= budget) || nsl.iter().all(|&n| n <= 8) {
                    break (prefix_sums(&nsl), nsl, strides.clone(), bytes);
                }
                // drop one slot from the region with the largest footprint
                let worst = (0..n_layers)
                    .filter(|&l| nsl[l] > 8)
                    .max_by_key(|&l| nsl[l] * strides[l])
                    .unwrap_or(0);
                nsl[worst] -= 1;
            }
        } else {
            let budget = pool_bytes(slot_stride);
            let n = (budget / slot_stride).clamp(1, n_layers * 128);
            // legacy uniform pool: one global slot set; nsl only feeds the
            // n_slots total the stats and pager gate read
            let mut nsl = vec![0usize; n_layers];
            nsl[0] = n;
            (vec![0u32; n_layers], nsl, vec![slot_stride; n_layers], n * slot_stride)
        };
        let n_slots: usize = nsl.iter().sum();
        let reg_off: Vec<u64> = nsl
            .iter()
            .zip(&strides)
            .scan(0u64, |acc, (n, s)| {
                let o = *acc;
                *acc += u64::try_from(*n).unwrap_or(0) * u64::try_from(*s).unwrap_or(0);
                Some(o)
            })
            .collect();
        let cache = alloc_bytes(cache_bytes)?;
        let pager = Pager::new(
            ExpertLayout {
                bytes_per_expert: layer_bytes.clone(),
                n_expert: 128,
                n_expert_used: 8,
            },
            n_layers,
            n_slots * slot_stride,
        );
        let required_host = layer_used.iter().sum::<usize>();
        let runtime = inkwell_core::runtime_config::RuntimeConfig::global()?;
        let available = crate::smart_mem::available_bytes();
        let reserve_mib = runtime.resources().host_ram_reserve_mib;
        let host_budget = crate::smart_mem::expert_pin_budget(available, runtime.resources());
        if required_host > host_budget {
            return Err(Error::Invalid(format!(
                "Inkling pinned expert storage exceeds the host RAM budget (needed_mib={}, available_mib={}, reserve_mib={reserve_mib}, budget_mib={}). Close memory-heavy applications or use --profile dedicated on a dedicated machine.",
                required_host.div_ceil(1 << 20), available >> 20, host_budget >> 20,
            )));
        }
        // Pin the host copies, then fill them in place from the mmaps.
        let mut host = Vec::with_capacity(n_layers);
        for (l, lgeom) in geom.iter().enumerate() {
            let buf = pin_host_uninit(layer_used[l])?;
            let ptr = buf.as_ptr();
            for (x, g) in lgeom.iter().enumerate() {
                copy_expert(md, &geom_proj_base(&md.experts, l, x, 0)?, ptr, g.host_off + g.off[0], g.gate.trel_bytes())?;
                copy_expert(md, &geom_proj_base(&md.experts, l, x, 1)?, ptr, g.host_off + g.off[3], g.up.trel_bytes())?;
                copy_expert(md, &geom_proj_base(&md.experts, l, x, 2)?, ptr, g.host_off + g.off[6], g.down.trel_bytes())?;
            }
            host.push(buf);
        }
        let h2d = CudaStream::with_priority(-1)?;
        let ev_gu = CudaEvent::dependency()?;
        let ev_dn = CudaEvent::dependency()?;
        let ev_cd = CudaEvent::dependency()?;
        // dispatch tables: every expert starts addressed at its pinned host
        // blob (zero-copy reads inside the gemv); the pump rewrites entries
        // to VRAM slots as the pager stages them. Rates are static.
        let desc_rows = alloc_bytes(n_layers * 128 * 9 * 8)?;
        let desc_rates = alloc_bytes(n_layers * 128 * 8)?;
        let desc_pin = pin_host_uninit(4 << 20)?;
        let n_keys = n_layers * 128;
        // tags + LFU counters + 128 per-visit rings of 8 map/miss entries
        let dp = alloc_bytes(n_slots * 4 + n_keys * 4 + 2 * 128 * 8 * 4)?;
        // pending-fill part counters (one per slot), resolve hit/miss stats,
        // per-expert blob sizes for the fill kernel, and its H2D byte total
        let pctl = alloc_bytes(n_slots * 4)?;
        let hm = alloc_bytes(16)?;
        let fill_bytes = alloc_bytes(8)?;
        let bytes_tab = alloc_bytes(n_layers * 128 * 8)?;
        let mut rows_h = vec![0u64; n_layers * 128 * 9];
        let mut rates_h = vec![0u8; n_layers * 128 * 8];
        let mut bytes_h = vec![0u64; n_layers * 128];
        for (l, lgeom) in geom.iter().enumerate() {
            let hb = host[l].as_ptr() as usize;
            for (x, g) in lgeom.iter().enumerate() {
                let eb = hb + g.host_off;
                let t = &mut rows_h[(l * 128 + x) * 9..(l * 128 + x) * 9 + 9];
                for (k, slot) in t.iter_mut().enumerate() {
                    *slot = (eb + g.off[k]) as u64;
                }
                bytes_h[l * 128 + x] = g.bytes as u64;
                let r = &mut rates_h[(l * 128 + x) * 8..(l * 128 + x) * 8 + 6];
                r[0] = g.gate.rate.ka;
                r[1] = u8::from(g.gate.rate.halfk);
                r[2] = g.up.rate.ka;
                r[3] = u8::from(g.up.rate.halfk);
                r[4] = g.down.rate.ka;
                r[5] = u8::from(g.down.rate.halfk);
            }
        }
        let pin = pin_host_uninit(rows_h.len() * 8 + rates_h.len())?;
        // SAFETY: the pinned block holds exactly rows + rates bytes and is
        // exclusively owned here until the uploads drain below.
        let base = pin.as_ptr();
        unsafe {
            base.copy_from_nonoverlapping(rows_h.as_ptr().cast::<u8>(), rows_h.len() * 8);
            #[expect(clippy::arithmetic_side_effects, reason = "allocation is exactly rows + rates bytes")]
            base.add(rows_h.len() * 8).copy_from_nonoverlapping(rates_h.as_ptr(), rates_h.len());
        }
        sys::memcpy_async(
            desc_rows.as_ptr().cast(),
            base.cast(),
            rows_h.len() * 8,
            sys::MEMCPY_H2D,
            h2d.raw(),
        )?;
        sys::memcpy_async(
            desc_rates.as_ptr().cast(),
            unsafe { base.add(rows_h.len() * 8) }.cast(),
            rates_h.len(),
            sys::MEMCPY_H2D,
            h2d.raw(),
        )?;
        // seed the pager state: every slot free (-1), every counter, ring
        // map and miss entry -1 (the resolve overwrites the rings per visit;
        // map -1 makes the pump skip an undrained ring)
        let dp_seed_len = n_slots * 4 + n_keys * 4 + 2 * 128 * 8 * 4;
        let dp_pin = pin_host_uninit(dp_seed_len)?;
        // SAFETY: the pinned block is exclusively owned here until the
        // upload drains below.
        unsafe {
            #[expect(clippy::cast_ptr_alignment, reason = "pinned allocs are 256-byte aligned")]
            for i in 0..n_slots + n_keys + 2 * 128 * 8 {
                dp_pin.as_ptr().cast::<i32>().add(i).write(-1);
            }
        }
        sys::memcpy_async(dp.as_ptr().cast(), dp_pin.as_ptr().cast(), dp_seed_len, sys::MEMCPY_H2D, h2d.raw())?;
        // pending part counters, stats counters and the fill kernel's byte
        // table start zeroed; one pinned seed image covers all of them. The
        // byte table lands at its upload offset FIRST, before any of the
        // async copies are queued: the copies read the pinned block on the
        // h2d stream, so a later host write could race an earlier queued
        // copy and seed a counter with blob bytes.
        let tab_off = n_slots * 4 + 16 + 8;
        let zero_len = tab_off + n_layers * 128 * 8;
        let zero_pin = pin_host_uninit(zero_len)?;
        // SAFETY: the pinned block is exclusively owned here until the
        // upload drains below.
        unsafe {
            std::ptr::write_bytes(zero_pin.as_ptr(), 0, tab_off);
            std::ptr::copy_nonoverlapping(
                bytes_h.as_ptr().cast::<u8>(),
                zero_pin.as_ptr().add(tab_off),
                n_layers * 128 * 8,
            );
        }
        sys::memcpy_async(pctl.as_ptr().cast(), zero_pin.as_ptr().cast(), n_slots * 4, sys::MEMCPY_H2D, h2d.raw())?;
        sys::memcpy_async(hm.as_ptr().cast(), zero_pin.as_ptr().cast(), 16, sys::MEMCPY_H2D, h2d.raw())?;
        sys::memcpy_async(fill_bytes.as_ptr().cast(), zero_pin.as_ptr().cast(), 8, sys::MEMCPY_H2D, h2d.raw())?;
        // SAFETY: the pinned block is exclusively owned here until the
        // upload drains below.
        unsafe {
            sys::memcpy_async(
                bytes_tab.as_ptr().cast(),
                zero_pin.as_ptr().add(tab_off).cast(),
                n_layers * 128 * 8,
                sys::MEMCPY_H2D,
                h2d.raw(),
            )?;
        }
        h2d.synchronize()?;
        Ok(Self {
            cache,
            slot_stride,
            n_slots,
            base: bases,
            nsl,
            strides,
            reg_off,
            pager,
            desc_rows,
            desc_rates,
            desc_pin,
            desc_off: 0,
            dp,
            pctl,
            hm,
            bytes_tab,
            fill_bytes,
            host,
            geom,
            h2d,
            ev_gu,
            ev_dn,
            ev_cd,
            staged_bytes: 0,
        })
    }

    fn total_host_bytes(&self) -> usize {
        self.host.iter().map(DeviceSlice::len).sum()
    }
}

/// The classified base name of expert `(l, x)`'s projection `p`
/// (0 gate, 1 up, 2 down).
fn geom_proj_base(
    experts: &[inkwell_st::ExpertDesc],
    l: usize,
    x: usize,
    p: usize,
) -> Result<String> {
    let e = experts
        .iter()
        .find(|e| e.layer as usize == l && e.expert as usize == x)
        .ok_or_else(|| Error::Format(format!("expert {l}.{x} not classified")))?;
    Ok(match p {
        0 => e.gate.base.to_string(),
        1 => e.up.base.to_string(),
        _ => e.down.base.to_string(),
    })
}

/// Copy one expert projection's trellis+suh+svh into the pinned layer blob at
/// absolute offset `off`: trellis first, then suh, svh.
fn copy_expert(
    md: &ModelDir,
    proj_base: &str,
    dst: *mut u8,
    off: usize,
    trel_b: usize,
) -> Result<()> {
    let trel = md
        .tensor(&format!("{proj_base}.trellis"))
        .ok_or_else(|| Error::Format(format!("missing tensor {proj_base}.trellis")))?;
    let suh = md
        .tensor(&format!("{proj_base}.suh"))
        .ok_or_else(|| Error::Format(format!("missing tensor {proj_base}.suh")))?;
    let svh = md
        .tensor(&format!("{proj_base}.svh"))
        .ok_or_else(|| Error::Format(format!("missing tensor {proj_base}.svh")))?;
    let tb = md.data(trel)?;
    if tb.len() != trel_b {
        return Err(Error::Format(format!("{proj_base}.trellis: {} bytes", tb.len())));
    }
    let sb = md.data(suh)?;
    let vb = md.data(svh)?;
    // SAFETY: dst is the pinned layer blob, sized to the layer's summed
    // expert bytes; the offsets come from the geometry pass and never
    // overlap.
    unsafe {
        let base = dst.add(off);
        std::ptr::copy_nonoverlapping(tb.as_ptr(), base, tb.len());
        std::ptr::copy_nonoverlapping(sb.as_ptr(), base.add(trel_b), sb.len());
        std::ptr::copy_nonoverlapping(vb.as_ptr(), base.add(trel_b + sb.len()), vb.len());
    }
    Ok(())
}

/// KV arenas per visit slot: F16, head-major `[8][cap][128]`.
/// The per-visit KV arenas: K/V device buffers, per-slot caps, total
/// allocated bytes.
type KvArenas = (Vec<ink::InkKvSlot>, Vec<DeviceSlice>, Vec<DeviceSlice>, Vec<usize>, usize);

fn position_fits_context(runtime: usize, training: usize, pos: usize) -> bool {
    pos < runtime.min(training)
}

fn swa_window_start(pos: usize, live: usize) -> usize {
    pos + 1 - live
}

#[test]
fn swa_window_movement() {
    for (pos, start) in [(1023, 0), (1024, 1), (1151, 128)] {
        assert_eq!(swa_window_start(pos, 1024), start);
    }
}

#[test]
fn position_checks_allocated_and_training_context() {
    assert!(position_fits_context(8192, 16384, 4096));
    assert!(position_fits_context(8192, 16384, 8191));
    assert!(!position_fits_context(8192, 16384, 8192));
    assert!(!position_fits_context(8192, 16384, 8193));
    assert!(!position_fits_context(16384, 8192, 8192));
}

fn build_kv(cfg: &InklingConfig, max_ctx: usize) -> Result<KvArenas> {
    let mut slots = Vec::new();
    let mut ks = Vec::new();
    let mut vs = Vec::new();
    let mut caps = Vec::new();
    let mut total = 0usize;
    for (layer, _pass) in cfg.visits() {
        let swa = !cfg.is_full_attn(layer);
        // SWA windows are stored compactly at absolute rows (the fused prep
        // appends at row = pos), so SWA slots need full-context rows too and
        // the attention reads the live window through a row-offset view.
        let cap = max_ctx;
        // the f16 KV data occupies the first half of the f32 arena; the 64
        // f32 of slack keep the h=7 sink row (row nkv) inside the allocation
        let floats = cap * if swa { 4 } else { 8 } * 128 + if swa { 64 } else { 0 };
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

/// Raw device byte allocation (pool arenas).
fn alloc_bytes(n: usize) -> Result<DeviceSlice> {
    let ptr = sys::malloc(n.max(256))?;
    Ok(unsafe { DeviceSlice::from_raw(ptr.cast(), n.max(256)) })
}

fn alloc_i32(n: usize) -> Result<DeviceSlice> {
    alloc_f32(n)
}

impl InklingEngine {
    fn alloc_scratch(max_ctx: usize) -> Result<(Scratch, usize)> {
        // split-attention partials cover the largest slot cap (SWA slots can
        // exceed max_ctx when the window is longer than the runtime context)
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
            qkvr_proj: alloc_f32(5 * 3072)?,
            qkvr_out: alloc_f32(5504 + 24 * (max_ctx + 1))?,
            tau_dev: alloc_f32(1)?,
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
            route_out: alloc_f32(16)?,
            arg_id: alloc_i32(1)?,
            arg_val: alloc_f32(1)?,
            xh_me: alloc_f32(16 * 2304)?,
            slots_dev: alloc_bytes(576)?,
            rates_dev: alloc_bytes(48)?,
            moe_descs: alloc_bytes(3 * 128 * 4 * 8)?,
            cur: alloc_f32(2304)?,
            fcur: alloc_f32(2304)?,
            prelude: alloc_f32(2304)?,
            bank: alloc_f32(32 * 2304)?,
            bank_outs: alloc_f32(6 * 2304)?,
            msgs: alloc_f32(4 * 2304)?,
            // wq|wg (n 3072): 2304+24576+512, wk|wv (1024): 11008,
            // wr (384): 5888, wo (k 3072, n 2304): 22016
            dense_ws: alloc_f32(2 * 27_392 + 2 * 11_008 + 5_888 + 22_016)?,
            head_ctr: alloc_i32(4_096)?,
        };
        let bytes = Self::sc_total(&sc);
        // the fused dense GEMVs' strip counters must start at zero (the
        // kernels self-reset them after every launch)
        sys::memset_async(sc.dense_ws.as_ptr().cast(), 0, sc.dense_ws.len(), null_stream)?;
        sys::memset_async(sc.head_ctr.as_ptr().cast(), 0, sc.head_ctr.len(), null_stream)?;
        sys::stream_sync(null_stream)?;
        Ok((sc, bytes))
    }

    /// Sum of the scratch slices' byte lengths (VRAM accounting).
    fn sc_total(sc: &Scratch) -> usize {
        [
            sc.in0.len(), sc.in1.len(), sc.in2.len(), sc.xh.len(), sc.t.len(), sc.q_out.len(),
            sc.k_out.len(), sc.v_out.len(), sc.r_out.len(), sc.gate_lin.len(), sc.wo_out.len(),
            sc.dynkv.len(),
            sc.qkvr_proj.len(), sc.qkvr_out.len(), sc.tau_dev.len(), sc.pos_dev.len(),
            sc.zeros.len(), sc.attn_out.len(), sc.fcur_n.len(), sc.rlogits.len(),
            sc.ctrl_pack.len(), sc.gu.len(), sc.hid.len(), sc.dn.len(), sc.ids8.len(),
            sc.w8.len(), sc.moe_out.len(), sc.part.len(), sc.cur_h.len(), sc.logits.len(),
            sc.head_ctr.len(),
            sc.gate_all.len(), sc.g3.len(), sc.route_out.len(), sc.arg_id.len(),
            sc.arg_val.len(), sc.cur.len(), sc.fcur.len(), sc.prelude.len(),
            sc.bank.len(), sc.bank_outs.len(), sc.msgs.len(), sc.dense_ws.len(),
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

    // -- segment graphs -------------------------------------------------------

    /// Launch the segment graph `key`, capturing it with `build` on first
    /// use. Captured work does not execute, so the first call instantiates
    /// and then launches: both paths leave the segment executed exactly once.
    fn run_seg(&mut self, key: u32, build: impl FnOnce(&mut Self) -> Result<()>) -> Result<()> {
        if self.loopcd.is_some() || !inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().graph_policy.graphs) {
            // debug escape hatch: run the segment's launches directly
            return build(self);
        }
        if self.capturing_visit {
            // a full-visit capture is in progress: inline the segment
            return build(self);
        }
        if let Some(&exec) = self.segs.get(&key) {
            return sys::graph_launch(exec, self.stream.raw());
        }
        sys::graph_begin_capture(self.stream.raw())?;
        match build(self) {
            Ok(()) => {}
            Err(e) => {
                // unwind the partial capture; its topology is discarded
                if let Ok(g) = sys::graph_end_capture(self.stream.raw()) {
                    // SAFETY: the captured topology, owned here.
                    unsafe {
                        sys::graph_destroy(g);
                    }
                }
                return Err(e);
            }
        }
        let graph = sys::graph_end_capture(self.stream.raw())?;
        let exec = sys::graph_instantiate(graph)?;
        // SAFETY: the topology is owned by the instantiated executable now.
        unsafe {
            sys::graph_destroy(graph);
        }
        sys::graph_launch(exec, self.stream.raw())?;
        self.segs.insert(key, exec);
        Ok(())
    }

    /// Loop-controller segment: fused rms2down + gain/forget launches (the
    /// legacy rms2cat -> ctrl gemv chain -> tanh-gain apply survives behind
    /// `INKWELL_NO_CTRL_FUSE=1`) straight into the inputs. `wide` selects the
    /// 3-column (attention) or 1-column (ffn) controller pack. The fused
    /// gain/forget kernel applies the tanh gain itself, and every pointer is
    /// a stable scratch buffer, so the segment stays graph-capturable.
    #[allow(clippy::fn_params_excessive_bools)]
    #[expect(clippy::too_many_lines, reason = "one linear controller pipeline; splitting it would hide the data flow")]
    fn seg_ctrl_build(&mut self, layer_ix: usize, wide: bool) -> Result<()> {
        let stream = &self.stream;
        let li = layer_ix - 6;
        let (pack_n, gate_base, g3_off) = if wide {
            (3 * 4608, 0usize, 0usize)
        } else {
            (4608, 192, 3 * 4608)
        };
        // Fused path (INKWELL_NO_CTRL_FUSE=1 restores the rms2cat + matvec
        // chain below): the down projection folds both RMS norms, the
        // gain/forget dots fold the tanh-gain apply. Two launches per
        // controller group, fixed grids, stable scratch pointers.
        if inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().projection_policy.ctrl_fuse) {
            if wide {
                let m0 = erng(&self.sc.msgs, 0, 2304);
                let m1 = erng(&self.sc.msgs, 2304, 2304);
                let m2 = erng(&self.sc.msgs, 2 * 2304, 2304);
                let gq = erng(&self.sc.gate_all, 0, 64);
                let gk = erng(&self.sc.gate_all, 64, 64);
                let gv = erng(&self.sc.gate_all, 128, 64);
                let ios = [
                    ink::CtrlTriadIo {
                        cur: &self.sc.in0,
                        msg: &m0,
                        down: &self.ws.ctrl_down[li][0].dev,
                        gate: &gq,
                        gain: &self.ws.ctrl_gf[li][0].0.dev,
                        forget: &self.ws.ctrl_gf[li][0].1.dev,
                        dst: &self.sc.in0,
                    },
                    ink::CtrlTriadIo {
                        cur: &self.sc.in1,
                        msg: &m1,
                        down: &self.ws.ctrl_down[li][1].dev,
                        gate: &gk,
                        gain: &self.ws.ctrl_gf[li][1].0.dev,
                        forget: &self.ws.ctrl_gf[li][1].1.dev,
                        dst: &self.sc.in1,
                    },
                    ink::CtrlTriadIo {
                        cur: &self.sc.in2,
                        msg: &m2,
                        down: &self.ws.ctrl_down[li][2].dev,
                        gate: &gv,
                        gain: &self.ws.ctrl_gf[li][2].0.dev,
                        forget: &self.ws.ctrl_gf[li][2].1.dev,
                        dst: &self.sc.in2,
                    },
                ];
                ink::ctrl_triad(&ios, 2304, stream)?;
            } else {
                let msg3 = erng(&self.sc.msgs, 3 * 2304, 2304);
                let gate = erng(&self.sc.gate_all, gate_base, 64);
                ink::ctrl_one(
                    &self.sc.fcur,
                    &msg3,
                    &self.ws.ctrl_down[li][3].dev,
                    &gate,
                    &self.ws.ctrl_gf[li][3].0.dev,
                    &self.ws.ctrl_gf[li][3].1.dev,
                    &self.sc.fcur,
                    2304,
                    stream,
                )?;
            }
            return Ok(());
        }
        let pb = erng(&self.sc.ctrl_pack, if wide { 0 } else { 3 * 4608 }, pack_n);
        // pack rows: wide = [in0, msg0, in1, msg1, in2, msg2];
        // narrow = [fcur, msg3]
        let mut rows: [*const f32; 6] =
            [std::ptr::null(); 6];
        if wide {
            for (j, (inp, msg)) in [
                (&self.sc.in0, 0usize),
                (&self.sc.in1, 1usize),
                (&self.sc.in2, 2usize),
            ]
            .into_iter()
            .enumerate()
            {
                rows[2 * j] = inp.as_f32();
                rows[2 * j + 1] = unsafe { self.sc.msgs.as_f32().add(msg * 2304) };
            }
        } else {
            rows[0] = self.sc.fcur.as_f32();
            rows[1] = unsafe { self.sc.msgs.as_f32().add(3 * 2304) };
        }
        let npairs2 = if wide { 6 } else { 2 };
        // SAFETY: the row pointers are live device buffers of 2304 f32; the
        // pack holds npairs2 * 2304 f32.
        unsafe {
            inkwell_rms2cat(rows.as_ptr(), pb.as_f32(), npairs2, 2304, stream.raw());
        }
        let ctrl = |s: &Self, ci: usize, gate: &DeviceSlice| {
            let (gain, forget) = (&s.ws.ctrl_gf[li][ci].0.dev, &s.ws.ctrl_gf[li][ci].1.dev);
            // the ffn controller's gain/forget land at g3[3*4608..]; the
            // attention controllers' at g3[j*4608..]
            let base = g3_off + if wide { ci * 4608 } else { 0 };
            ink::kv_sconv(
                gain,
                forget,
                gate,
                gate,
                &erng(&s.sc.g3, base, 2304),
                &erng(&s.sc.g3, base + 2304, 2304),
                2304,
                32,
                stream,
            )
        };
        if wide {
            let d0 = self.ws.ctrl_down[li][0].dev;
            let d1 = self.ws.ctrl_down[li][1].dev;
            let d2 = self.ws.ctrl_down[li][2].dev;
            let p0 = erng(&pb, 0, 4608);
            let p1 = erng(&pb, 4608, 4608);
            let p2 = erng(&pb, 2 * 4608, 4608);
            let gq = erng(&self.sc.gate_all, 0, 64);
            let gk = erng(&self.sc.gate_all, 64, 64);
            let gv = erng(&self.sc.gate_all, 128, 64);
            ink::kv_sconv(&d0, &d1, &p0, &p1, &gq, &gk, 64, 2304, stream)?;
            ink::kv_sconv(&d2, &d2, &p2, &p2, &gv, &gv, 64, 2304, stream)?;
            for j in 0..3 {
                let gate = erng(&self.sc.gate_all, j * 64, 64);
                ctrl(self, j, &gate)?;
            }
            for j in 0..3 {
                let msg = erng(&self.sc.msgs, j * 2304, 2304);
                let inp = [&self.sc.in0, &self.sc.in1, &self.sc.in2][j];
                ink::ctrl_apply(
                    &erng(&self.sc.g3, j * 4608, 4608),
                    inp,
                    &msg,
                    inp,
                    2304,
                    2304,
                    stream,
                )?;
            }
        } else {
            let dd = self.ws.ctrl_down[li][3].dev;
            let gate = erng(&self.sc.gate_all, gate_base, 64);
            ink::kv_sconv(&dd, &dd, &pb, &pb, &gate, &gate, 64, 2304, stream)?;
            ctrl(self, 3, &gate)?;
            ink::ctrl_apply(
                &erng(&self.sc.g3, 3 * 4608, 4608),
                &self.sc.fcur,
                &erng(&self.sc.msgs, 3 * 2304, 2304),
                &self.sc.fcur,
                2304,
                2304,
                stream,
            )?;
        }
        Ok(())
    }

    /// Attention segment: staged inputs (+tau) -> five projections -> dynamic
    /// taps -> fused prep -> split attention (live `n_kv` through `nkv_dev`)
    /// -> wo projection -> post-conv into the device residual.
    ///
    /// `use_dnk` selects the graph-stable form (capacity grid, live `n_kv`
    /// through `nkv_dev`, K/V from row 0); the SWA path runs directly with
    /// the live length and a K/V view offset by the window start, because
    /// the offset changes every token and would freeze into a capture.
    #[allow(
        clippy::too_many_lines,
        clippy::fn_params_excessive_bools,
        clippy::too_many_arguments
    )]
    #[expect(clippy::too_many_lines, reason = "one linear attention pipeline; splitting it would hide the data flow")]
    fn seg_attn_build(
        &mut self,
        v: usize,
        layer_ix: usize,
        is_swa: bool,
        shared_swa: bool,
        cap: usize,
        bstride: usize,
        nkv_live: usize,
        use_dnk: bool,
        kv_off: usize,
    ) -> Result<()> {
        let stream = &self.stream;
        let kin = if shared_swa { &self.sc.in0 } else { &self.sc.in1 };
        let vin = if shared_swa { &self.sc.in0 } else { &self.sc.in2 };
        // token mode: the scalars live in this visit's slice of the
        // once-per-token `tok_dev` upload; the kernels dereference the
        // slice, so no per-visit H2D nodes ride the graph. The shared
        // single-value buffers belong to the per-visit graphs, which the
        // host rewrites between launches.
        let tok_tau = erng(&self.tok_dev, v * 4, 1);
        let tok_nkv = erng(&self.tok_dev, v * 4 + 1, 1);
        let tok_kvoff = erng(&self.tok_dev, v * 4 + 2, 1);
        let tau_ref = if self.token_mode { &tok_tau } else { &self.sc.tau_dev };
        let nkv_ref = if self.token_mode { &tok_nkv } else { &self.nkv_dev };
        let kvoff_ref = if self.token_mode { &tok_kvoff } else { &self.kvoff_dev };
        if !self.token_mode {
            if !is_swa {
                sys::memcpy_async(
                    self.sc.tau_dev.as_ptr().cast(),
                    self.stage.src(ST_TAU).cast(),
                    4,
                    sys::MEMCPY_H2D,
                    stream.raw(),
                )?;
            }
            if use_dnk {
                sys::memcpy_async(
                    self.nkv_dev.as_ptr().cast(),
                    self.stage.src(ST_NKV).cast(),
                    4,
                    sys::MEMCPY_H2D,
                    stream.raw(),
                )?;
                if is_swa {
                    sys::memcpy_async(
                        self.kvoff_dev.as_ptr().cast(),
                        self.stage.src(ST_KVOFF).cast(),
                        4,
                        sys::MEMCPY_H2D,
                        stream.raw(),
                    )?;
                }
            }
        }
        let g = &self.ws.glue[layer_ix];
        let wq = &self.ws.exl3[layer_ix][0];
        let wk = &self.ws.exl3[layer_ix][1];
        let wv = &self.ws.exl3[layer_ix][2];
        let wr = &self.ws.exl3[layer_ix][3];
        let wg = &self.ws.exl3[layer_ix][5];
        // fused dense path (origin/master's batchf): one merged had_in and one
        // batched gemv+had_out launch for the five same-K projections; every
        // output stays bit-identical to the per-projection chain below.
        // The CH2/stream cores cover kk = ka*2+halfk in 3..=8 and 10 only.
        let dense_kk_ok = [wq, wk, wv, wr, wg].iter().all(|w| {
            let kk = i32::from(w.rate.ka) * 2 + i32::from(w.rate.halfk);
            (3..=8).contains(&kk) || kk == 10
        });
        if inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().projection_policy.dense_fuse) && dense_kk_ok {
            const WQ: usize = 0;
            const WK: usize = 27_392;
            const WV: usize = 38_400;
            const WR: usize = 49_408;
            const WG: usize = 55_296;
            let weights = [wq, wk, wv, wr, wg];
            let inputs = [&self.sc.in0, kin, vin, &self.sc.in0, &self.sc.in0];
            let outs = [
                erng(&self.sc.qkvr_proj, 0, 3072),
                erng(&self.sc.qkvr_proj, 3 * 3072, 1024),
                erng(&self.sc.qkvr_proj, 4 * 3072, 1024),
                erng(&self.sc.qkvr_proj, 2 * 3072, 384),
                self.sc.gate_lin.range(0, self.sc.gate_lin.len()),
            ];
            let offs = [WQ, WK, WV, WR, WG];
            let xs: Vec<&DeviceSlice> = inputs.to_vec();
            let suhs: Vec<&DeviceSlice> = weights.iter().map(|w| &w.suh).collect();
            let xhs: Vec<DeviceSlice> = offs
                .iter()
                .map(|&off| erng(&self.sc.dense_ws, off, 2304))
                .collect();
            let xhs: Vec<&DeviceSlice> = xhs.iter().collect();
            exl3::dense_had_in_n(&xs, &suhs, &xhs, 2304, stream)?;
            let tgt = i64::from(exl3::DenseGemvBatchArgs::split_k_target());
            let mut projs: Vec<exl3::DenseGemvProj> = Vec::with_capacity(5);
            for (z, w) in weights.iter().enumerate() {
                let (tk, tn) = exl3::proj_shape(w.k, w.n)?;
                let nb = (tn + 7) / 8;
                let mut nky = 1i32;
                while i64::from(nb) * i64::from(nky) < tgt && nky < 8 && nky * 2 <= tk {
                    nky *= 2;
                }
                let base = self.sc.dense_ws.as_f32();
                projs.push(exl3::DenseGemvProj {
                    trel: w.trel.as_const_ptr().cast(),
                    xh: unsafe { base.add(offs[z]) },
                    svh: w.svh.as_const_ptr().cast(),
                    y: outs[z].as_f32(),
                    t: unsafe { base.add(offs[z] + 2304) },
                    ctr: unsafe { base.add(offs[z] + 2304 + 8 * w.n).cast::<i32>() },
                    tk,
                    tn,
                    ka: i32::from(w.rate.ka),
                    halfk: i32::from(w.rate.halfk),
                    nky,
                    nb,
                });
            }
            let args = exl3::DenseGemvBatchArgs::build(&projs)
                .ok_or_else(|| Error::Invalid("dense gemv batch exceeds 512 blocks".into()))?;
            exl3::dense_gemv_batchf(&args, stream)?;
        } else {
            wq.forward(&self.sc.in0, &self.sc.xh, &self.sc.t, &erng(&self.sc.qkvr_proj, 0, 3072), stream)?;
            wk.forward(kin, &self.sc.xh, &self.sc.t, &erng(&self.sc.qkvr_proj, 3 * 3072, 1024), stream)?;
            wv.forward(vin, &self.sc.xh, &self.sc.t, &erng(&self.sc.qkvr_proj, 4 * 3072, 1024), stream)?;
            wr.forward(&self.sc.in0, &self.sc.xh, &self.sc.t, &erng(&self.sc.qkvr_proj, 2 * 3072, 384), stream)?;
            wg.forward(&self.sc.in0, &self.sc.xh, &self.sc.t, &self.sc.gate_lin, stream)?;
        }
        if let (Some(kp), Some(vp)) = (&self.ws.kconv_proj[layer_ix], &self.ws.vconv_proj[layer_ix]) {
            ink::kv_sconv(&kp.dev, &vp.dev, kin, vin, &erng(&self.sc.dynkv, 0, 32), &erng(&self.sc.dynkv, 32, 32), 32, 1152, stream)?;
        }
        let kv_scale = if is_swa { 1.0 / 5.0f32.sqrt() } else { 1.0 / 3.0 };
        // mode 2 recomputes the ring distance as `nkv-1-j`, the true distance
        // of window row `j` under the compact offset view; identical to the
        // linear clamp while the window has not wrapped.
        let sink = ink::SinkGather {
            w: Some(&g.sink_bf16),
            inp: Some(&self.sc.in0),
            rel_bias: Some(&g.rel_bf16),
            pos: Some(&self.sc.pos_dev),
            dnkv: if use_dnk { Some(nkv_ref) } else { None },
            bias_off: 5504,
            ystride: bstride,
            nkv_static: if use_dnk { bstride } else { nkv_live },
            ncols2: 1152,
            mode: if is_swa { 2 } else { 0 },
            swa: i32::try_from(self.cfg.swa).unwrap_or(0),
            rel_extent: usize::try_from(self.cfg.rel_extent).unwrap_or(0),
        };
        ink::attn_qkvr_prep(
            &self.sc.qkvr_proj,
            3072,
            if is_swa { None } else { Some(&self.sc.dynkv) },
            Some(&g.k_conv_dev),
            Some(&g.v_conv_dev),
            Some(&g.q_clip_dev),
            Some(&g.rel_clip_dev),
            if is_swa { None } else { Some(tau_ref) },
            &self.kv_conv[v],
            0,
            1024,
            &self.sc.qkvr_out,
            &self.sc.pos_dev,
            Some(&self.kv_k[v]),
            Some(&self.kv_v[v]),
            cap,
            128,
            24,
            8,
            16,
            kv_scale,
            self.cfg.qk_clip,
            self.cfg.rel_clip,
            Some(sink),
            stream,
        )?;
        let q_dev = erng(&self.sc.qkvr_out, 0, 3072);
        let bias = erng(&self.sc.qkvr_out, 5504, 24 * bstride);
        // SWA reads the live window through a row-offset view; full slots
        // read from row 0 with the live length behind `nkv_dev`
        let k_view = self.kv_k[v].range(kv_off, self.kv_k[v].len() - kv_off);
        let v_view = self.kv_v[v].range(kv_off, self.kv_v[v].len() - kv_off);
        let st = ink::AttnStrides {
            k_s1: 256,
            k_s2: cap * 256,
            v_s1: 256,
            v_s2: cap * 256,
            q_s2: 128,
            b_s2: bstride,
        };
        // A captured compact SWA window can move after capture. Only split
        // attention consumes the live device offset; keep that graph topology
        // even when the window still starts at row zero.
        let nkv_arg = if use_dnk { cap } else { nkv_live };
        if (use_dnk && is_swa)
            || inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().attention_policy.attn_split)
            || nkv_arg > ink::EXACT_MAX_NKV
        {
            ink::attn_decode_split(
                &k_view,
                &v_view,
                &q_dev,
                &bias,
                &self.sc.zeros,
                &self.sc.part,
                &self.sc.attn_out,
                24,
                8,
                nkv_arg,
                if use_dnk { Some(nkv_ref) } else { None },
                if use_dnk && is_swa { Some(kvoff_ref) } else { None },
                st,
                ink::KvFormat::F16,
                512,
                ATTN_SCALE,
                stream,
            )?;
        } else {
            ink::attn_decode_exact(
                &k_view,
                &v_view,
                &q_dev,
                &bias,
                &self.sc.zeros,
                &self.sc.attn_out,
                8,
                nkv_arg,
                if use_dnk { Some(nkv_ref) } else { None },
                st,
                ATTN_SCALE,
                stream,
            )?;
        }
        let wo = &self.ws.exl3[layer_ix][4];
        exl3::had_in_gated(&self.sc.attn_out, &self.sc.gate_lin, &wo.suh, &self.sc.xh, 3072, stream)?;
        // fused gemv + had_out (master's gemv_sf_ch2); the ctr region is the
        // wo slot of `dense_ws` (pre-zeroed once, kernel self-resets)
        let wo_kk = i32::from(wo.rate.ka) * 2 + i32::from(wo.rate.halfk);
        if inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().projection_policy.dense_fuse)
            && ((3..=8).contains(&wo_kk) || wo_kk == 10)
        {
            let (tk, tn) = exl3::proj_shape(wo.k, wo.n)?;
            let nb = (tn + 7) / 8;
            let tgt = i64::from(exl3::DenseGemvBatchArgs::split_k_target());
            #[expect(
                clippy::cast_sign_loss,
                reason = "proj shapes are positive kernel dims"
            )]
            let tk_us = tk as usize;
            let mut nky = 1usize;
            while i64::from(nb) * i64::try_from(nky).unwrap_or(i64::MAX) < tgt
                && nky < 8
                && nky * 2 <= tk_us
            {
                nky *= 2;
            }
            exl3::dense_gemv_sf_ch2(
                &wo.trel,
                &self.sc.xh,
                &wo.svh,
                &self.sc.wo_out,
                &erng(&self.sc.dense_ws, 82_688 + 3072, 8 * wo.n),
                &erng(&self.sc.dense_ws, 82_688 + 3072 + 8 * wo.n, 512),
                wo.k,
                wo.n,
                wo.rate,
                nky,
                stream,
            )?;
        } else {
            exl3::gemv_m1(&wo.trel, &self.sc.xh, &self.sc.t, wo.k, wo.n, wo.rate, wo.nky, stream)?;
            exl3::had_out(&self.sc.t, &wo.svh, &self.sc.wo_out, wo.n, wo.nky, wo.n, stream)?;
        }
        // post-conv straight into the device residual; boundary layers take
        // no residual (their block push already captured the pre-attention
        // value). Each visit captures its own graph, so the branch bakes in.
        let (ap_off, ap_len) = self.ws.g_attn_post(layer_ix);
        let boundary = layer_ix.is_multiple_of(self.cfg.attn_res_block_size as usize);
        unsafe {
            inkwell_conv_post(
                self.sc.wo_out.as_f32(),
                self.conv_a[v].as_f32(),
                erng(&self.ws.glue_dev, ap_off, ap_len).as_f32(),
                if boundary { std::ptr::null() } else { self.sc.cur.as_f32() },
                1.0 / 5.0f32.sqrt(),
                self.sc.cur.as_f32(),
                2304,
                stream.raw(),
            );
        }
        Ok(())
    }

    /// Router segment: device FFN norm -> fused gate GEMV + top-8 router ->
    /// staged weights|ids readback.
    fn seg_route_build(&mut self, layer_ix: usize, k: usize, wscale: f32, ring_ix: usize) -> Result<()> {
        let stream = &self.stream;
        let (fn_off, _) = self.ws.g_ffn_norm(layer_ix);
        kernels::rmsnorm_f32(
            &self.sc.fcur,
            &erng(&self.ws.glue_dev, fn_off, 2304),
            &self.sc.fcur_n,
            1,
            2304,
            1e-6,
            stream,
        )?;
        ink::gate_router_fused(
            &self.ws.glue[layer_ix].gate_inp.dev,
            &self.sc.fcur_n,
            &self.ws.glue[layer_ix].gate_bias_dev,
            &self.sc.route_out,
            128,
            1152,
            k,
            wscale,
            6.103_515_6e-5,
            stream,
        )?;
        // into the visit's readback ring slot; the slot index is a function
        // of the visit index, so it stays stable across graph replays.
        // Token mode skips it: the resident device pager never reads the
        // ring, and 48 D2H nodes would serialize the token graph.
        if !self.token_mode {
            sys::memcpy_async(
                self.route_pin.as_ptr().wrapping_add(ring_ix * 64).cast(),
                self.sc.route_out.as_const_ptr().cast(),
                64,
                sys::MEMCPY_D2H,
                stream.raw(),
            )?;
        }
        Ok(())
    }

    /// Head segment: device head input -> unembed -> softcap -> device argmax
    /// -> staged id|value readback.
    fn seg_head_build(&mut self, k_log: usize) -> Result<()> {
        self.head_unembed()?;
        let stream = &self.stream;
        ink::softcap(&self.sc.logits, 201_088, self.cfg.softcap, stream)?;
        self.stage_argmax(k_log)
    }

    fn stage_argmax(&self, k_log: usize) -> Result<()> {
        let stream = &self.stream;
        kernels::argmax_f32(&self.sc.logits, &self.sc.arg_id, &self.sc.arg_val, k_log, 1, stream)?;
        sys::memcpy_async(
            self.stage.dst(ST_ARG).cast(),
            self.sc.arg_id.as_const_ptr().cast(),
            4,
            sys::MEMCPY_D2H,
            stream.raw(),
        )?;
        Ok(())
    }

    // -- per-visit forward ---------------------------------------------------

    /// One layer visit. `msgs` is present on loop passes > 0.
    ///
    /// # Errors
    /// CUDA failures or a corrupted scratch layout.
    #[expect(clippy::fn_params_excessive_bools, reason = "the visit flags mirror the visit table")]
    fn visit(&mut self, layer: u32, kv_slot: usize, conv_slot: usize, msgs: bool) -> Result<()> {
        self.visit_inner(layer, kv_slot, conv_slot, msgs)
    }

    /// Device rows mixed by the residual-stack softmax mix: the pushed
    /// block ring slots plus the live residual.
    fn mix_rows(&self) -> Vec<*const f32> {
        let mut rows: Vec<*const f32> = self
            .block_slots
            .iter()
            .map(|&s| unsafe { self.sc.bank.as_f32().add(s * 2304).cast_const() })
            .collect();
        rows.push(self.sc.cur.as_f32());
        rows
    }

    /// One device-to-device copy queued on the compute stream.
    fn d2d(&self, dst: &DeviceSlice, src: &DeviceSlice, n: usize) -> Result<()> {
        // SAFETY: both slices are live device buffers of at least n f32; the
        // memcpy itself is memory-safe on live device allocations.
        sys::memcpy_async(
            dst.as_ptr().cast(),
            src.as_const_ptr().cast(),
            n * 4,
            sys::MEMCPY_D2D,
            self.stream.raw(),
        )
    }

    #[expect(clippy::fn_params_excessive_bools, reason = "the visit flags mirror the visit table")]
    fn visit_inner(&mut self, layer: u32, kv_slot: usize, conv_slot: usize, msgs: bool) -> Result<()> {
        let layer_ix = usize::try_from(layer).unwrap_or(0);
        let is_swa = !self.cfg.is_full_attn(layer);
        let pos = self.pos;
        let n_kv: usize = if is_swa {
            ((pos as usize) + 1).min(self.cfg.swa as usize)
        } else {
            pos as usize + 1
        };
        if !self.token_mode {
            // token mode stages these into the visit's own slice before the
            // token graph launches (stage_visit_scalars); the shared slots
            // would race across the token graph's queued scalar nodes
            if !is_swa {
                #[expect(clippy::cast_precision_loss, reason = "positions stay below 2^24, exact in f32")]
                let p = pos.max(8192) as f32;
                let tau = 1.0 + 0.1 * (p / 8192.0).ln();
                self.stage.write_f32(ST_TAU, &[tau]);
            }
            self.stage.write_u32(ST_NKV, u32::try_from(n_kv).unwrap_or(u32::MAX));
            let kv_off = if is_swa { swa_window_start(pos as usize, n_kv) * 256 } else { 0 };
            if is_swa {
                self.stage.write_u32(ST_KVOFF, u32::try_from(kv_off / 256).unwrap_or(u32::MAX));
            }
        }
        // boundary layers push the pre-attention residual onto the block
        // ring; the device copy is the visit body's first op (before the
        // attention overwrites the residual), while the host bookkeeping and
        // the two mix row tables are resolved here: the full-visit capture
        // bakes the tables, and the FFN mix includes this visit's own slot
        let boundary = layer_ix.is_multiple_of(self.cfg.attn_res_block_size as usize);
        let push_slot = if boundary {
            let slot = self.bank_next % 32;
            self.bank_next += 1;
            Some(slot)
        } else {
            None
        };
        let attn_rows = self.mix_rows();
        if let Some(slot) = push_slot {
            self.block_slots.push(slot);
        }
        let ffn_rows = self.mix_rows();
        let ring_ix = kv_slot % 128;
        // refresh the mix row tables the body reads from device memory: the
        // row set changes per token, so a captured graph must not bake them
        // (this memcpy runs outside the capture, over pinned staging)
        let mut mbuf = [0u8; 168];
        for (i, &p) in attn_rows.iter().enumerate().take(9) {
            mbuf[i * 8..i * 8 + 8].copy_from_slice(&(p as usize as u64).to_ne_bytes());
        }
        #[expect(clippy::cast_possible_truncation, reason = "the mix takes at most 9 rows")]
        let attn_n = attn_rows.len() as u32;
        mbuf[160..164].copy_from_slice(&attn_n.to_ne_bytes());
        for (i, &p) in ffn_rows.iter().enumerate().take(9) {
            mbuf[80 + i * 8..88 + i * 8].copy_from_slice(&(p as usize as u64).to_ne_bytes());
        }
        #[expect(clippy::cast_possible_truncation, reason = "the mix takes at most 9 rows")]
        let ffn_n = ffn_rows.len() as u32;
        mbuf[164..168].copy_from_slice(&ffn_n.to_ne_bytes());
        let mst = ST_MIX + kv_slot * ST_MIX_SLICE;
        self.stage.write_bytes(mst, &mbuf);
        if !self.token_mode {
            // token mode uploads every visit's table in one bulk H2D per
            // token (feed_token); the visit's kernels read their own slice
            sys::memcpy_async(
                self.mix_dev.as_ptr().cast(),
                self.stage.src(mst).cast(),
                ST_MIX_SLICE,
                sys::MEMCPY_H2D,
                self.stream.raw(),
            )?;
        }
        if self.loopcd.is_none() && FUSED_MOE.load(std::sync::atomic::Ordering::Relaxed)
            && inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().graph_policy.graphs)
            && inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().graph_policy.visit_graph)
        {
            // whole-token capture in progress: the visit body inlines into
            // the token graph (`capturing_visit` stays set for the whole
            // loop, so nested run_seg calls inline instead of launching or
            // re-capturing), and the pump/event bookkeeping runs once per
            // token outside the capture (an event record captured into a
            // graph cannot be waited on or queried, cudaError 1)
            if self.token_mode {
                self.visit_body(layer, kv_slot, conv_slot, msgs, push_slot)?;
                return Ok(());
            }
            // one graph per visit index: every launch from the input mix to
            // the FFN post-conv replays with a single host call; the route
            // readback lands in the ring and the pump runs between visits
            self.drain_route_pump()?;
            self.run_seg(10_000 + u32::try_from(kv_slot).unwrap_or(0), |s| {
                s.capturing_visit = true;
                let r = s.visit_body(layer, kv_slot, conv_slot, msgs, push_slot);
                s.capturing_visit = false;
                r
            })?;
            // both records sit outside the capture: an event record captured
            // into a graph cannot be waited on or queried (cudaError 1)
            // until the graph has executed, and the pump drains on both
            self.route_ev[ring_ix].record(&self.stream)?;
            self.pool.ev_cd.record(&self.stream)?;
            if self.route_q.len() >= 128 {
                self.route_q.pop_front();
            }
            self.route_q.push_back((layer, ring_ix));
            return Ok(());
        }
        self.visit_body(layer, kv_slot, conv_slot, msgs, push_slot)?;
        // no capture here, so the expert pipeline may record its own
        // completion event; the resident path defers the record to the
        // caller (moe_forward_desc skips it), keep the ordering contract
        if FUSED_MOE.load(std::sync::atomic::Ordering::Relaxed) {
            self.pool.ev_cd.record(&self.stream)?;
            // without the full-visit graph the route readback still needs
            // its ring event and the pump its per-visit drain, or every
            // expert read stays on the zero-copy blob path
            self.route_ev[ring_ix].record(&self.stream)?;
            if self.route_q.len() >= 128 {
                self.route_q.pop_front();
            }
            self.route_q.push_back((layer, ring_ix));
            self.drain_route_pump()?;
        }
        Ok(())
    }

    /// The visit pipeline's device work, from the input mix to the FFN
    /// post-conv. Called either directly (legacy, sub-segment graphs) or
    /// inside a full-visit capture. The mix row tables and the boundary slot
    /// are resolved by the caller: a capture bakes them, so they must be
    /// pure functions of the visit index.
    #[expect(clippy::too_many_lines, reason = "one linear per-visit pipeline; splitting it would hide the data flow")]
    #[expect(clippy::fn_params_excessive_bools, reason = "the visit flags mirror the visit table")]
    fn visit_body(
        &mut self,
        layer: u32,
        kv_slot: usize,
        conv_slot: usize,
        msgs: bool,
        push_slot: Option<usize>,
    ) -> Result<()> {
        let layer_ix = usize::try_from(layer).unwrap_or(0);
        let is_swa = !self.cfg.is_full_attn(layer);
        let pos = self.pos;
        let dim = 2304usize;
        #[expect(clippy::cast_precision_loss, reason = "fixed 2304 lanes, exact in f32")]
        let mix_scale = 1.0 / (dim as f32).sqrt();
        let n_kv: usize = if is_swa {
            ((pos as usize) + 1).min(self.cfg.swa as usize)
        } else {
            pos as usize + 1
        };
        let cap = self.kv_cap[kv_slot];
        let bstride = (self.sc.qkvr_out.len() / 4 - 5504) / 24;
        // token mode reads this visit's slice of the once-per-token bulk
        // upload (42 f32 = 168 B per visit)
        let (aw_off, _) = self.ws.g_attn_norm(layer_ix);
        let weights = if is_swa {
            [aw_off; 3]
        } else {
            [
                self.ws.g_q_inp(layer_ix).0,
                self.ws.g_k_inp(layer_ix).0,
                self.ws.g_v_inp(layer_ix).0,
            ]
        };
        let shared_swa = shared_swa_input((is_swa && !msgs).then_some(weights));
        let mbase = if self.token_mode { kv_slot * 42 } else { 0 };
        let tp = Instant::now();
        if let Some(slot) = push_slot {
            self.d2d(
                &erng(&self.sc.bank, slot * 2304, 2304),
                &self.sc.cur,
                2304,
            )?;
        }

        // 1. attention input mix (layers >= 1 mix the residual stack)
        if layer_ix >= 1 {
            let (qoff, _) = self.ws.g_attn_query(layer_ix);
            // row table + count live in device memory; token mode reads this
            // visit's slice of the once-per-token bulk upload
            let attn_tab = erng(&self.mix_dev, mbase, 18);
            let attn_cnt = erng(&self.mix_dev, mbase + 40, 1);
            if is_swa {
                ink::mix_ptrs_dev(
                    &attn_tab,
                    &attn_cnt,
                    &erng(&self.ws.glue_dev, qoff, 2304),
                    &self.sc.in0,
                    dim,
                    1,
                    mix_scale,
                    &self.stream,
                )?;
                if !shared_swa {
                    self.d2d(&self.sc.in1, &self.sc.in0, 2304)?;
                    self.d2d(&self.sc.in2, &self.sc.in0, 2304)?;
                }
            } else {
                for (j, dst) in [&self.sc.in0, &self.sc.in1, &self.sc.in2].into_iter().enumerate() {
                    ink::mix_ptrs_dev(
                        &attn_tab,
                        &attn_cnt,
                        &erng(&self.ws.glue_dev, qoff + j * 2304, 2304),
                        dst,
                        dim,
                        1,
                        mix_scale,
                        &self.stream,
                    )?;
                }
            }
        } else {
            self.d2d(&self.sc.in0, &self.sc.cur, 2304)?;
            if !shared_swa {
                self.d2d(&self.sc.in1, &self.sc.cur, 2304)?;
                self.d2d(&self.sc.in2, &self.sc.cur, 2304)?;
            }
        }

        acc(&T_MIX, tp);
        // 2. loop controllers q/k/v (segment graph + device apply)
        let tp = Instant::now();
        if msgs {
            self.run_seg(u32::try_from(kv_slot).unwrap_or(0) * 4, |s| {
                s.seg_ctrl_build(layer_ix, true)
            })?;
        }

        acc(&T_CTRL, tp);
        let tp = Instant::now();
        // 3. input norms (device)
        let legacy_norm = !inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().rms_mul3);
        if shared_swa && !legacy_norm {
            let row = &self.sc.in0;
            ink::rmsnorm_mul1(row, &erng(&self.ws.glue_dev, aw_off, 2304), row, 2304, &self.stream)?;
        } else if is_swa && legacy_norm {
            let w = erng(&self.ws.glue_dev, aw_off, 2304);
            let rows = [&self.sc.in0, &self.sc.in1, &self.sc.in2];
            for dev in &rows[..if shared_swa { 1 } else { 3 }] {
                kernels::rmsnorm_f32(dev, &w, dev, 1, 2304, 1e-6, &self.stream)?;
            }
        } else {
            let refs = [
                erng(&self.ws.glue_dev, weights[0], 2304),
                erng(&self.ws.glue_dev, weights[1], 2304),
                erng(&self.ws.glue_dev, weights[2], 2304),
            ];
            let d0 = &self.sc.in0;
            let d1 = &self.sc.in1;
            let d2 = &self.sc.in2;
            ink::rmsnorm_mul3(&[d0, d1, d2], &[&refs[0], &refs[1], &refs[2]], &[d0, d1, d2], 2304, &self.stream)?;
        }

        // 4. attention segment graph: five projections, dynamic taps, fused
        // prep (live n_kv through the device scalar), split attention, wo
        // projection, post-conv into the device residual
        // event timing inside a full-visit capture would record into the
        // graph (unmeasurable, and reusing the events afterwards fails)
        let gpu =
            PROF_GPU.load(std::sync::atomic::Ordering::Relaxed)
                && !self.capturing_visit;
        if gpu {
            self.ev_t0.record(&self.stream)?;
        }
        if is_swa {
            // the graph-stable SWA form: capacity grid, live n_kv and the
            // window base row through device scalars
            // the graph-stable SWA form: capacity grid, live n_kv and the
            // window base row through device scalars. A captured launch
            // cannot take the legacy row-offset view: its base pointer is a
            // launch parameter and the offset changes per token.
            let use_dnk = self.capturing_visit
                || inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().attention_policy.swa_dnk);
            let kv_off = if use_dnk {
                0
            } else {
                swa_window_start(pos as usize, n_kv) * 256
            };
            self.seg_attn_build(kv_slot, layer_ix, true, shared_swa, cap, bstride, n_kv, use_dnk, kv_off)?;
        } else {
            self.run_seg(u32::try_from(kv_slot).unwrap_or(0) * 4 + 1, |s| {
                s.seg_attn_build(kv_slot, layer_ix, false, false, cap, bstride, n_kv, true, 0)
            })?;
        }
        acc(&T_ATTN, tp);

        // 5. FFN: mix, ctrl, norm, router, experts, post-conv
        let (fq_off, _) = self.ws.g_ffn_query(layer_ix);
        let ffn_tab = erng(&self.mix_dev, mbase + 20, 18);
        let ffn_cnt = erng(&self.mix_dev, mbase + 41, 1);
        ink::mix_ptrs_dev(
            &ffn_tab,
            &ffn_cnt,
            &erng(&self.ws.glue_dev, fq_off, 2304),
            &self.sc.fcur,
            dim,
            1,
            mix_scale,
            &self.stream,
        )?;

        if msgs {
            self.run_seg(u32::try_from(kv_slot).unwrap_or(0) * 4 + 2, |s| {
                s.seg_ctrl_build(layer_ix, false)
            })?;
        }
        acc(&T_FFN, tp);
        let tp = Instant::now();
        // fused router segment: FFN norm, gate GEMV + sigmoid/bias top-k +
        // weight normalization in one launch; the pager needs the 8 ids on
        // the host, so one 64 B readback (weights stay on device)
        // event timing inside a full-visit capture would record into the
        // graph (unmeasurable, and reusing the events afterwards fails)
        let gpu =
            PROF_GPU.load(std::sync::atomic::Ordering::Relaxed)
                && !self.capturing_visit;
        if gpu {
            self.ev_t0.record(&self.stream)?;
        }
        let ring_ix = kv_slot % 128;
        self.run_seg(u32::try_from(kv_slot).unwrap_or(0) * 4 + 3, |s| {
            s.seg_route_build(
                layer_ix,
                s.cfg.n_expert_used as usize,
                s.cfg.expert_weights_scale,
                ring_ix,
            )
        })?;
        // legacy path: synchronize so the ids can be read on the host; the
        // descriptor path drains the pump from the caller instead
        if !FUSED_MOE.load(std::sync::atomic::Ordering::Relaxed) {
            self.stream.synchronize()?;
            if gpu {
                self.ev_t1.record(&self.stream)?;
                let ms = sys::event_elapsed_ms(self.ev_t0.raw(), self.ev_t1.raw()).unwrap_or(0.0);
                G_ROUTE.fetch_add(ms_us(ms), std::sync::atomic::Ordering::Relaxed);
            }
        }

        let ids: Option<Vec<i32>> = if FUSED_MOE.load(std::sync::atomic::Ordering::Relaxed) {
            None
        } else {
            // the route readback landed in this visit's ring slot (the
            // legacy path synchronizes just above, so it is complete)
            let mut rb = [0f32; 16];
            // SAFETY: the ring slot holds this visit's 64 B readback.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.route_pin.as_f32().add(ring_ix * 16),
                    rb.as_mut_ptr(),
                    16,
                );
            }
            Some(rb[8..16].iter().map(|f| f32::to_bits(*f).cast_signed()).collect())
        };

        acc(&T_ROUTE, tp);
        let tp = Instant::now();
        if gpu {
            self.ev_t0.record(&self.stream)?;
        }
        if FUSED_MOE.load(std::sync::atomic::Ordering::Relaxed) {
            Self::moe_forward_desc(&mut self.pool, &self.sc, layer_ix, self.cfg.situ_beta, self.cfg.situ_linear_beta, &erng(&self.sc.route_out, 8, 8), &erng(&self.sc.route_out, 0, 8), ring_ix, &self.stream, &self.ev_t2, &self.ev_t3, !self.capturing_visit)?;
        } else {
            let ids = ids.unwrap_or_default();
            Self::moe_forward(&mut self.pool, &self.sc, &self.stage, layer_ix, self.cfg.situ_beta, self.cfg.situ_linear_beta, &ids, &erng(&self.sc.route_out, 0, 8), &self.stream, &self.ev_t2, &self.ev_t3)?;
        }
        if gpu {
            self.ev_t1.record(&self.stream)?;
            let ms = |a: &CudaEvent, b: &CudaEvent| sys::event_elapsed_ms(a.raw(), b.raw()).unwrap_or(0.0);
            G_MOE.fetch_add(ms_us(ms(&self.ev_t0, &self.ev_t1)), std::sync::atomic::Ordering::Relaxed);
            G_MOE_GU.fetch_add(ms_us(ms(&self.ev_t0, &self.ev_t2)), std::sync::atomic::Ordering::Relaxed);
            G_MOE_DN.fetch_add(ms_us(ms(&self.ev_t2, &self.ev_t3)), std::sync::atomic::Ordering::Relaxed);
            G_MOE_WS.fetch_add(ms_us(ms(&self.ev_t3, &self.ev_t1)), std::sync::atomic::Ordering::Relaxed);
        }
        acc(&T_MOE, tp);
        // FFN post-conv straight into the device residual (the residual is
        // the attention block's output, still untouched in `cur`)
        let (ffn_post_off, ffn_post_len) = self.ws.g_ffn_post(layer_ix);
        let post_scale = 1.0 / 5.0f32.sqrt();
        unsafe {
            inkwell_conv_post(
                self.sc.moe_out.as_f32(),
                self.conv_f[conv_slot].as_f32(),
                erng(&self.ws.glue_dev, ffn_post_off, ffn_post_len).as_f32(),
                self.sc.cur.as_f32(),
                post_scale,
                self.sc.cur.as_f32(),
                2304,
                self.stream.raw(),
            );
        }
        Ok(())
    }

    /// The fused multi-expert launch sequence, shared by the host-dispatch
    /// and resident-dispatch paths: gate/up had-in + gemv + had-out, situ,
    /// down had-in + gemv + had-out, weighted sum. `waits` gates the fill
    /// stream events (no-ops in resident mode, where nothing is staged).
    #[expect(clippy::too_many_arguments, reason = "one linear expert pipeline; the args are the pipeline's stages")]
    #[expect(clippy::fn_params_excessive_bools, reason = "the wait gate mirrors the fill-path mode")]
    #[expect(clippy::too_many_lines, reason = "one linear expert pipeline; the args are the pipeline's stages")]
    fn moe_fused_launch(
        sc: &Scratch,
        g0: &ExpertGeom,
        w8: &DeviceSlice,
        situ_beta: f32,
        situ_linear_beta: f32,
        stream: &CudaStream,
        ev_gu_t: &CudaEvent,
        ev_dn_t: &CudaEvent,
        ev_dn: &CudaEvent,
        ev_cd: &CudaEvent,
        waits: bool,
        record_cd: bool,
        timing: bool,
    ) -> Result<()> {
        let (kg, ng) = (g0.gate.k, g0.gate.n);
        let (kd, nd) = (g0.down.k, g0.down.n);
        // SAFETY/ABI: the kernels read the u64 row pointers from this
        // device buffer; the allocation is at least 8-byte aligned
        #[expect(clippy::cast_ptr_alignment, reason = "576 B alloc holds 8-byte row pointers")]
        let base = sc.slots_dev.as_ptr().cast::<u64>();
        let rates_ptr = sc.rates_dev.as_ptr();
        let xh = sc.xh_me.as_f32();
        let t = sc.t.as_f32();
        // gate+up: 16 rows (gates 0..7, ups 8..15) in one launch per stage
        // the stream-decode core beats the ring pipeline on these
        // batched narrow shapes; `INKWELL_FUSED_RING=1` opts back out
        let use_sgemv = !inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().expert_policy.fused_ring);
        // the router segment wrote this visit's 8 expert ids to
        // route_out[8..16] on device; the patched-cubin gemv indexes its
        // descriptor tables by them
        // SAFETY: route_out holds 16 f32; the id half starts at element 8.
        let ids_dev = unsafe { sc.route_out.as_f32().add(8).cast::<i32>() };
        #[expect(clippy::cast_ptr_alignment, reason = "table allocs are 256-byte aligned")]
        let mdescs = sc.moe_descs.as_f32().cast::<u64>();
        unsafe {
            #[expect(clippy::cast_possible_truncation, clippy::cast_possible_wrap, reason = "kernel launch ABI: i32/i64 dims and raw u64 row pointers")]
            {
                inkwell_inkling_moe_had_in(
                    sc.fcur_n.as_f32(), 0, base.add(16), xh, kg as i32, 16, stream.raw(),
                );
            }
        }
        // The patched-cubin gemv (master's CH2 nopless kernel) writes raw
        // gemv results into the same t-plane layout the runtime gemv uses,
        // so the de-interleaved had-out fold runs after it exactly as in
        // the fallback (with nky=1: the cubin covers the full k range in
        // one pass, single plane).
        let ch2_gu = CH2_MOE.load(std::sync::atomic::Ordering::Relaxed)
            && !inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().ch2_policy.ch2_nogu)
            && unsafe {
                inkwell_inkling_moe_gemv_ch2_gu(mdescs, ids_dev, xh, t, stream.raw()) == 1
            };
        if !ch2_gu {
            unsafe {
                #[expect(clippy::cast_possible_truncation, clippy::cast_possible_wrap, reason = "kernel launch ABI: i32/i64 dims and raw u64 row pointers")]
                {
                    if use_sgemv {
                        inkwell_inkling_moe_gemv_s(
                            base, xh, t, (kg / 16) as i32, (ng / 16) as i32,
                            rates_ptr, g0.gate.nky as i32, 16, stream.raw(),
                        );
                    } else {
                        inkwell_inkling_moe_gemv(
                            base, xh, t, (kg / 16) as i32, (ng / 16) as i32,
                            rates_ptr, g0.gate.nky as i32, 16, 2, stream.raw(),
                        );
                    }
                }
            }
        }
        unsafe {
            #[expect(clippy::cast_possible_truncation, clippy::cast_possible_wrap, reason = "kernel launch ABI: i32/i64 dims and raw u64 row pointers")]
            {
                // gates: planes ky*16 + row (row 0..7); ups: planes
                // ky*16 + 8 + row; both fold into gu[slot*2304 | +1152].
                // The cubin path wrote single planes (nky=1).
                let nky_g = if ch2_gu { 1 } else { g0.gate.nky as i32 };
                inkwell_inkling_moe_had_out_zs(
                    t, base.add(32), sc.gu.as_f32(), 2304,
                    ng as i32, nky_g, 16, 8, stream.raw(),
                );
                inkwell_inkling_moe_had_out_zs(
                    t.add(8 * ng), base.add(40),
                    sc.gu.as_f32().add(1152), 2304,
                    ng as i32, nky_g, 16, 8, stream.raw(),
                );
            }
        }
        if timing && PROF_GPU.load(std::sync::atomic::Ordering::Relaxed) {
            ev_gu_t.record(stream)?;
        }
        // hidden = situ(gate, up) for all 8 slots, then the down projections
        exl3::situ_pair(&sc.gu, None, &sc.hid, situ_beta, situ_linear_beta, 1152, 8, stream)?;
        if waits {
            stream.wait_event(ev_dn)?;
        }
        unsafe {
            #[expect(clippy::cast_possible_truncation, clippy::cast_possible_wrap, reason = "kernel launch ABI: i32/i64 dims and raw u64 row pointers")]
            {
                inkwell_inkling_moe_had_in(
                    sc.hid.as_f32(), kd as i64, base.add(56), xh, kd as i32, 8, stream.raw(),
                );
            }
        }
        let ch2_dn = CH2_MOE.load(std::sync::atomic::Ordering::Relaxed)
            && !inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().ch2_policy.ch2_nodn)
            && unsafe {
                inkwell_inkling_moe_gemv_ch2_dn(mdescs, ids_dev, xh, t, stream.raw())
                    == 1
            };
        if !ch2_dn {
            unsafe {
                #[expect(clippy::cast_possible_truncation, clippy::cast_possible_wrap, reason = "kernel launch ABI: i32/i64 dims and raw u64 row pointers")]
                {
                    if use_sgemv {
                        inkwell_inkling_moe_gemv_s(
                            base.add(48), xh, t, (kd / 16) as i32, (nd / 16) as i32,
                            rates_ptr.add(32), g0.down.nky as i32, 8, stream.raw(),
                        );
                    } else {
                        inkwell_inkling_moe_gemv(
                            base.add(48), xh, t, (kd / 16) as i32, (nd / 16) as i32,
                            rates_ptr.add(32), g0.down.nky as i32, 8, 1, stream.raw(),
                        );
                    }
                }
            }
        }
        unsafe {
            #[expect(clippy::cast_possible_truncation, clippy::cast_possible_wrap, reason = "kernel launch ABI: i32/i64 dims and raw u64 row pointers")]
            {
                inkwell_inkling_moe_had_out(
                    t, base.add(64), sc.dn.as_f32(), 2304,
                    nd as i32, g0.down.nky as i32, 8, stream.raw(),
                );
            }
        }
        if timing && PROF_GPU.load(std::sync::atomic::Ordering::Relaxed) {
            ev_dn_t.record(stream)?;
        }
        exl3::expert_wsum(&sc.dn, w8, None, &sc.moe_out, 2304, 8, stream)?;
        // an event record captured into a graph cannot be waited on or
        // queried until the graph has executed; the caller records ev_cd
        // outside the capture in resident mode
        if record_cd {
            ev_cd.record(stream)?;
        }
        Ok(())
    }

    /// Drain completed route readbacks: process every pending visit whose
    /// ring event has fired, in order. Called from the visit loop (cheap
    /// polls) and once per token after the head sync (full drain, before
    /// the next token's readbacks reuse the ring slots).
    fn drain_route_pump(&mut self) -> Result<()> {
        while let Some(&(pl, ix)) = self.route_q.front() {
            if !self.route_ev[ix].query()? {
                break;
            }
            self.route_q.pop_front();
            let pin = self.route_pin.as_f32();
            let mut rb = [0f32; 16];
            // SAFETY: the ring slot holds 64 B written by the visit's
            // readback, which the event above guarantees is complete.
            unsafe { std::ptr::copy_nonoverlapping(pin.add(ix * 16), rb.as_mut_ptr(), 16) };
            let ids: Vec<u32> = rb[8..16].iter().map(|f| f32::to_bits(*f)).collect();
            self.pump_experts(pl, &ids, ix)?;
        }
        Ok(())
    }

    /// Async expert pump. Device pager: a no-op — the resolve/stage/fill
    /// kernels own slot placement, staging and tag flips on the compute
    /// stream inside the visit graph (see `moe_forward_desc`), so the host
    /// has nothing to drain per visit. Legacy: resolve the given visit's
    /// ids in the LFU pager, queue fills on the staging stream, and rewrite
    /// the dispatch-table entries of filled (slot address) and evicted
    /// (host blob) experts. Everything is stream-ordered on the staging
    /// stream; the compute stream is never blocked. Correctness never
    /// depends on this: an unstaged expert's table entry simply still
    /// points at its zero-copy host blob.
    fn pump_experts(&mut self, layer: u32, ids: &[u32], _ring_ix: usize) -> Result<()> {
        let layer_ix = usize::try_from(layer).unwrap_or(0);
        if fused_dev_pager() && self.pool.n_slots <= 2048 {
            return Ok(());
        }
        // resolve also refreshes the LFU state for the next visit
        let _slots = self.pool.pager.resolve(layer, ids);
        let fills = self.pool.pager.take_fills();
        let evictions = self.pool.pager.take_evictions();
        if fills.is_empty() && evictions.is_empty() {
            return Ok(());
        }
        let stride = self.pool.slot_stride;
        let cache_ptr = self.pool.cache.as_ptr() as usize;
        let h2d = self.pool.h2d.raw();
        if !fills.is_empty() {
            // a refill must not overwrite a slot a queued gemv still reads
            self.pool.h2d.wait_event(&self.pool.ev_cd)?;
            for &(_, e, s) in &fills {
                let eix = usize::try_from(e).unwrap_or(0);
                let g = &self.pool.geom[layer_ix][eix];
                let src = self.pool.host[layer_ix].as_const_ptr().wrapping_add(g.host_off + g.off[0]);
                let dst = (cache_ptr + usize::try_from(s).unwrap_or(0) * stride + g.off[0]) as *mut u8;
                sys::memcpy_async(dst.cast(), src.cast(), g.down_off, sys::MEMCPY_H2D, h2d)?;
            }
            self.pool.ev_gu.record(&self.pool.h2d)?;
            for &(_, e, s) in &fills {
                let eix = usize::try_from(e).unwrap_or(0);
                let g = &self.pool.geom[layer_ix][eix];
                let src = self.pool.host[layer_ix].as_const_ptr().wrapping_add(g.host_off + g.off[6]);
                let dst = (cache_ptr + usize::try_from(s).unwrap_or(0) * stride + g.off[6]) as *mut u8;
                sys::memcpy_async(dst.cast(), src.cast(), g.bytes - g.down_off, sys::MEMCPY_H2D, h2d)?;
                self.pool.staged_bytes += u64::try_from(g.bytes).unwrap_or(0);
            }
            self.pool.ev_dn.record(&self.pool.h2d)?;
        }
        // descriptor entry updates: 9 u64 per expert, bump-allocated in the
        // pinned ring and copied H2D behind the fills (same stream order)
        let n_entries = fills.len() + evictions.len();
        if n_entries > 0 {
            let bytes = n_entries * 9 * 8;
            if self.pool.desc_off + bytes > self.pool.desc_pin.len() {
                // the pinned ring wraps: the compute stream may still hold
                // pending table updates reading the old region, so drain it
                // before the host rewrites the space
                self.stream.synchronize()?;
                self.pool.h2d.synchronize()?;
                self.pool.desc_off = 0;
            }
            let base = self.pool.desc_pin.as_ptr();
            let mut off = self.pool.desc_off;
            let mut updates: Vec<(usize, [u64; 9])> = Vec::with_capacity(n_entries);
            for &(_, e, s) in &fills {
                let eix = usize::try_from(e).unwrap_or(0);
                let g = &self.pool.geom[layer_ix][eix];
                let eb = cache_ptr + usize::try_from(s).unwrap_or(0) * stride;
                let mut row = [0u64; 9];
                for (k, slot) in row.iter_mut().enumerate() {
                    *slot = (eb + g.off[k]) as u64;
                }
                updates.push(((layer_ix * 128 + eix) * 9, row));
            }
            for &(el, ee) in &evictions {
                let eix = usize::try_from(ee).unwrap_or(0);
                let lix = usize::try_from(el).unwrap_or(0);
                let g = &self.pool.geom[lix][eix];
                let eb = self.pool.host[lix].as_ptr() as usize + g.host_off;
                let mut row = [0u64; 9];
                for (k, slot) in row.iter_mut().enumerate() {
                    *slot = (eb + g.off[k]) as u64;
                }
                updates.push(((lix * 128 + eix) * 9, row));
            }
            for (dest_idx, row) in &updates {
                // SAFETY: the pinned ring has room for `bytes` (checked above)
                // and each write stays within the bumped region.
                unsafe {
                    base.add(off)
                        .copy_from_nonoverlapping(row.as_ptr().cast::<u8>(), 9 * 8);
                }
                // the table updates ride the COMPUTE stream, not the staging
                // stream: a graph queued behind them then sees either the
                // whole old entry or the whole new one. On the staging stream
                // an update could tear mid-entry while a queued graph's
                // gather reads the table, and a torn eviction entry points
                // some rows at a slot already refilled with another expert's
                // weights.
                sys::memcpy_async(
                    self.pool.desc_rows.as_ptr().wrapping_add(dest_idx * 8).cast(),
                    unsafe { base.add(off) }.cast(),
                    9 * 8,
                    sys::MEMCPY_H2D,
                    self.stream.raw(),
                )?;
                off += 9 * 8;
            }
            self.pool.desc_off = off;
        }
        Ok(())
    }

    /// Resident-dispatch expert pipeline: the router ids never reach the
    /// host, the descriptor tables resolve every expert to its pool slot or
    /// zero-copy blob on device. `ring` indexes the per-visit pager rings
    /// (the visit's kv ring slot, stable across graph replays); `timing` is
    /// false inside a full-visit capture, where piece-event records would
    /// poison the events.
    #[expect(clippy::too_many_arguments, reason = "one linear expert pipeline; the args are the pipeline's stages")]
    #[expect(clippy::fn_params_excessive_bools, reason = "the timing gate mirrors the capture state the caller knows")]
    fn moe_forward_desc(
        pool: &mut ExpertPool,
        sc: &Scratch,
        layer_ix: usize,
        situ_beta: f32,
        situ_linear_beta: f32,
        ids_dev: &DeviceSlice,
        w8: &DeviceSlice,
        ring: usize,
        stream: &CudaStream,
        ev_gu_t: &CudaEvent,
        ev_dn_t: &CudaEvent,
        timing: bool,
    ) -> Result<()> {
        G_FUSED_VISITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let g0 = &pool.geom[layer_ix][0];
        #[expect(clippy::cast_ptr_alignment, reason = "table allocs are 256-byte aligned")]
        let rtab = pool.desc_rows.as_ptr().cast::<u64>();
        let ttab = pool.desc_rates.as_ptr();
        // SAFETY: the id table holds 8 valid expert indices for this layer;
        // the descriptor tables cover all 128 experts of every layer and the
        // scratch buffers are the 576 B / 48 B / 12 KiB tables the gemv ABI
        // expects.
        unsafe {
            #[expect(clippy::cast_ptr_alignment, reason = "table allocs are 256-byte aligned")]
            inkwell_moe_gather2(
                ids_dev.as_const_ptr().cast(),
                rtab.add(layer_ix * 128 * 9),
                sc.slots_dev.as_f32().cast::<u64>(),
                ttab.add(layer_ix * 128 * 8),
                sc.rates_dev.as_f32().cast::<u8>(),
                sc.moe_descs.as_f32().cast::<u64>(),
                stream.raw(),
            );
        }
        if fused_dev_pager()
            // the resolve kernel's shared tag array covers DP_NS_MAX slots;
            // a larger pool simply stays on the zero-copy blob path
            && pool.n_slots <= 2048
        {
            // device pager, all on the compute stream inside the visit
            // graph: the resolve claims slots (hits) or marks a pending
            // slot per miss, the stage kernel repoints the per-visit tables
            // at every slotted expert (hits AND pending misses), and the
            // fill kernel bulk-copies each miss's pinned host blob into its
            // pending slot before flipping its tag — stream order puts the
            // gemv behind every fill it depends on, so a miss costs one
            // fast contiguous DMA instead of a scattered zero-copy read
            // plus the host pump's duplicate fill.
            let nslots = i32::try_from(pool.nsl[layer_ix]).unwrap_or(1);
            let slot_base = i32::try_from(pool.base[layer_ix]).unwrap_or(0);
            let key_base = i32::try_from(layer_ix * 128).unwrap_or(0);
            let ring_i = i32::try_from(ring).unwrap_or(0);
            let stride_l = pool.strides[layer_ix] as u64;
            let cnt_off = pool.n_slots * 4;
            let n_keys = pool.geom.len() * 128;
            let mm_off = cnt_off + n_keys * 4;
            // SAFETY: the pager state covers n_slots tags + n_keys counters
            // + 128 rings of 8 map/miss entries, plus the per-slot fill
            // counters and stats; the descriptor tables cover every (layer,
            // expert); all pointers are live for the launch, and the ring
            // index is the visit's kv ring slot, unique among queued visits.
            unsafe {
                inkwell_exl3_dp_resolve(
                    ids_dev.as_const_ptr().cast(),
                    pool.dp.as_f32().add(pool.base[layer_ix] as usize).cast::<i32>(),
                    pool.dp.as_f32().add(cnt_off / 4).cast::<i32>(),
                    pool.dp.as_f32().add(mm_off / 4).cast::<i32>(),
                    pool.dp.as_f32().add(mm_off / 4).cast::<i32>(),
                    nslots,
                    slot_base,
                    key_base,
                    ring_i,
                    pool.pctl.as_f32().cast::<i32>(),
                    #[expect(clippy::cast_ptr_alignment, reason = "counter allocs are 256-byte aligned")]
                    pool.hm.as_f32().cast::<u64>(),
                    stream.raw(),
                );
                inkwell_exl3_dp_stage(
                    rtab.add(layer_ix * 128 * 9),
                    ids_dev.as_const_ptr().cast(),
                    pool.dp.as_f32().add(mm_off / 4).cast::<i32>(),
                    #[expect(clippy::cast_ptr_alignment, reason = "table allocs are 256-byte aligned")]
                    sc.slots_dev.as_f32().cast::<u64>(),
                    #[expect(clippy::cast_ptr_alignment, reason = "table allocs are 256-byte aligned")]
                    sc.moe_descs.as_f32().cast::<u64>(),
                    pool.cache.as_ptr(),
                    pool.reg_off[layer_ix],
                    stride_l,
                    slot_base,
                    ring_i,
                    stream.raw(),
                );
                inkwell_exl3_dp_fill(
                    rtab.add(layer_ix * 128 * 9),
                    ids_dev.as_const_ptr().cast(),
                    pool.dp.as_f32().add(mm_off / 4).cast::<i32>(),
                    pool.dp.as_f32().cast::<i32>(),
                    pool.pctl.as_f32().cast::<i32>(),
                    pool.cache.as_ptr(),
                    pool.reg_off[layer_ix],
                    stride_l,
                    #[expect(clippy::cast_ptr_alignment, reason = "counter allocs are 256-byte aligned")]
                    pool.bytes_tab.as_f32().cast::<u64>(),
                    #[expect(clippy::cast_ptr_alignment, reason = "counter allocs are 256-byte aligned")]
                    pool.fill_bytes.as_f32().cast::<u64>(),
                    key_base,
                    slot_base,
                    16,
                    ring_i,
                    stream.raw(),
                );
            }
        }
        Self::moe_fused_launch(sc, g0, w8, situ_beta, situ_linear_beta, stream, ev_gu_t, ev_dn_t, &pool.ev_dn, &pool.ev_cd, false, false, timing)
    }

    /// Router output -> experts: pool stage (LFU resolve + H2D fills on the
    /// high-priority stream), gate/up gemvs, situ, down gemvs, weighted sum.
    /// Weights are read from VRAM pool slots; an expert the pager could not
    /// slot falls back to its pinned host blob (zero-copy, the pre-pool path).
    #[expect(clippy::too_many_arguments, reason = "one linear expert pipeline; the args are the pipeline's stages")]
    #[expect(clippy::too_many_lines, reason = "one linear expert pipeline; splitting it would hide the data flow")]
    fn moe_forward(
        pool: &mut ExpertPool,
        sc: &Scratch,
        stage: &Stage,
        layer_ix: usize,
        situ_beta: f32,
        situ_linear_beta: f32,
        ids: &[i32],
        w8: &DeviceSlice,
        stream: &CudaStream,
        ev_gu_t: &CudaEvent,
        ev_dn_t: &CudaEvent,
    ) -> Result<()> {
        let ids_u: Vec<u32> = ids.iter().map(|&e| u32::try_from(e).unwrap_or(0)).collect();
        let layer_u = u32::try_from(layer_ix).unwrap_or(0);
        let slots = pool.pager.resolve(layer_u, &ids_u);
        let fills = pool.pager.take_fills();
        let stride = pool.slot_stride;
        let cache_ptr = pool.cache.as_ptr();
        let h2d = pool.h2d.raw();
        // the fill stream must not lap the compute stream: a refill that
        // reuses a slot has to wait until every gemv queued behind the last
        // pool visit has read it
        pool.h2d.wait_event(&pool.ev_cd)?;
        // gate/up pieces first (the gemvs need them), down pieces behind so
        // their copies overlap the gate/up math
        for &(_, e, s) in &fills {
            let (eix, s_base) = (e as usize, s as usize * stride);
            let g = pool.geom[layer_ix][eix];
            let src = pool.host[layer_ix].as_const_ptr().wrapping_add(g.host_off + g.off[0]);
            let dst = cache_ptr.wrapping_add(s_base + g.off[0]);
            sys::memcpy_async(dst.cast(), src.cast(), g.down_off, sys::MEMCPY_H2D, h2d)?;
        }
        pool.ev_gu.record(&pool.h2d)?;
        for &(_, e, s) in &fills {
            let (eix, s_base) = (e as usize, s as usize * stride);
            let g = pool.geom[layer_ix][eix];
            let src = pool.host[layer_ix].as_const_ptr().wrapping_add(g.host_off + g.off[6]);
            let dst = cache_ptr.wrapping_add(s_base + g.off[6]);
            sys::memcpy_async(
                dst.cast(),
                src.cast(),
                g.bytes - g.down_off,
                sys::MEMCPY_H2D,
                h2d,
            )?;
            pool.staged_bytes += u64::try_from(g.bytes).unwrap_or(0);
        }
        pool.ev_dn.record(&pool.h2d)?;
        // Fused path: the multi-expert kernels address weights through
        // per-expert base pointers (pool slot, or the pinned host blob for
        // an expert the pager could not slot), so a miss reads zero-copy
        // inside the gemv instead of gating the visit on its staging copy.
        // Per-expert quant rates ride in a side table, so mixed-rate UD
        // experts take the fused launches too.
        let fused = FUSED_MOE.load(std::sync::atomic::Ordering::Relaxed) && ids.len() == 8;
        if fused {
            // chain semantics: the gate/up fills complete before the kernels
            // read pool slots; an expert the pager could not slot reads its
            // weights zero-copy from the pinned host blob, so the fills no
            // longer gate the launches. `INKWELL_FUSED_HOST=0` opts back out.
            let host_fallback =
                !inkwell_core::runtime_config::startup_var("INKWELL_FUSED_HOST").is_ok_and(|v| v == "0");
            if host_fallback {
                G_FUSED_VISITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                stream.wait_event(&pool.ev_gu)?;
                let g0 = &pool.geom[layer_ix][usize::try_from(ids[0]).unwrap_or(0)];
                let cache_base = pool.cache.as_ptr() as usize;
                // Per-row weight/scale pointers: row = expert*2 + proj for
                // gate/up (16 rows), expert for down (8 rows). An expert the
                // pager could not slot reads its weights zero-copy from the
                // pinned host blob inside the gemv (the chain path's
                // fallback), so the fused launches run every visit while the
                // copy engine stages its slot for later ones. The blob layout
                // offsets differ per rate, so each row carries its own
                // pointers instead of a shared expert base + offsets.
                let expert_base = |i: usize| -> usize {
                    let s = slots[i];
                    let g = &pool.geom[layer_ix][usize::try_from(ids[i]).unwrap_or(0)];
                    if s == inkwell_pager::NONE {
                        pool.host[layer_ix].as_const_ptr() as usize + g.host_off
                    } else {
                        cache_base + usize::try_from(s).unwrap_or(0) * stride
                    }
                };
                let mut rows = [0u64; 72];
                let mut rates = [0u8; 48];
                for (i, &eid) in ids.iter().enumerate() {
                    let g = &pool.geom[layer_ix][usize::try_from(eid).unwrap_or(0)];
                    let eb = expert_base(i);
                    // De-interleaved row layout (gates 0..7, ups 8..15; suh /
                    // svh / rate tables in the same order) so the fused
                    // gemv's had_in outputs read as two slot-major planes —
                    // the layout the patched-cubin gemv consumes. Row r's
                    // rate pair lives at rates[2 * r].
                    rows[i] = (eb + g.off[0]) as u64;
                    rows[8 + i] = (eb + g.off[3]) as u64;
                    rows[16 + i] = (eb + g.off[1]) as u64;
                    rows[24 + i] = (eb + g.off[4]) as u64;
                    rows[32 + i] = (eb + g.off[2]) as u64;
                    rows[40 + i] = (eb + g.off[5]) as u64;
                    rows[48 + i] = (eb + g.off[6]) as u64;
                    rows[56 + i] = (eb + g.off[7]) as u64;
                    rows[64 + i] = (eb + g.off[8]) as u64;
                    rates[2 * i] = g.gate.rate.ka;
                    rates[2 * i + 1] = u8::from(g.gate.rate.halfk);
                    rates[2 * (8 + i)] = g.up.rate.ka;
                    rates[2 * (8 + i) + 1] = u8::from(g.up.rate.halfk);
                    rates[32 + 2 * i] = g.down.rate.ka;
                    rates[32 + 2 * i + 1] = u8::from(g.down.rate.halfk);
                }
                stage.write_u64s(ST_SLOTS, &rows);
                sys::memcpy_async(
                    sc.slots_dev.as_ptr().cast(),
                    stage.src(ST_SLOTS).cast(),
                    576,
                    sys::MEMCPY_H2D,
                    stream.raw(),
                )?;
                stage.write_bytes(ST_RATES, &rates);
                sys::memcpy_async(
                    sc.rates_dev.as_ptr().cast(),
                    stage.src(ST_RATES).cast(),
                    48,
                    sys::MEMCPY_H2D,
                    stream.raw(),
                )?;
                // The patched-cubin gemv stages index the master-format desc
                // tables by expert id (route_out[8..16]); build them on
                // device from the pool's per-layer tables like the resident
                // path does (this also rewrites slots_dev/rates_dev with
                // the same pointers the host build above produced).
                #[expect(clippy::cast_ptr_alignment, reason = "table allocs are 256-byte aligned")]
                unsafe {
                    inkwell_moe_gather2(
                        sc.route_out.as_f32().add(8).cast::<i32>(),
                        pool.desc_rows.as_ptr().cast::<u64>().add(layer_ix * 128 * 9),
                        sc.slots_dev.as_f32().cast::<u64>(),
                        pool.desc_rates.as_ptr().add(layer_ix * 128 * 8),
                        sc.rates_dev.as_f32().cast::<u8>(),
                        sc.moe_descs.as_f32().cast::<u64>(),
                        stream.raw(),
                    );
                }
                Self::moe_fused_launch(sc, g0, w8, situ_beta, situ_linear_beta, stream, ev_gu_t, ev_dn_t, &pool.ev_dn, &pool.ev_cd, true, true, true)?;
                return Ok(());
            }
        }
        // hit experts first: their weights are already resident, so their
        // gemvs run while the copy engine fills the misses; only a missing
        // expert's own kernels queue behind its fill
        G_CHAIN_VISITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let miss_ids: Vec<u32> = fills.iter().map(|&(_, e, _)| e).collect();
        for wait in [false, true] {
            if wait {
                stream.wait_event(&pool.ev_gu)?;
            }
            for (sl, &eid) in ids.iter().enumerate() {
                let eix = usize::try_from(eid).unwrap_or(0);
                if miss_ids.contains(&(u32::try_from(eix).unwrap_or(u32::MAX))) != wait {
                    continue;
                }
                let g = pool.geom[layer_ix][eix];
                // cache slot, or the pinned host blob when the pager ran dry
                let host = slots[sl] == inkwell_pager::NONE;
                let x_off = if host { g.host_off } else { slots[sl] as usize * stride };
                let blob = if host { &pool.host[layer_ix] } else { &pool.cache };
                let gu_g = erng(&sc.gu, sl * 2304, 1152);
                let suh = blob.range(x_off + g.off[1], ExpertGeom::suh_bytes(&g.gate));
                exl3::had_in(&sc.fcur_n, &suh, &sc.xh, g.gate.k, stream)?;
                let trel = blob.range(x_off + g.off[0], g.gate.trel_bytes());
                exl3::gemv_m1(&trel, &sc.xh, &sc.t, g.gate.k, g.gate.n, g.gate.rate, g.gate.nky, stream)?;
                let svh = blob.range(x_off + g.off[2], ExpertGeom::svh_bytes(&g.gate));
                exl3::had_out(&sc.t, &svh, &gu_g, g.gate.n, g.gate.nky, g.gate.n, stream)?;
                let gu_u = erng(&sc.gu, sl * 2304 + 1152, 1152);
                let suh = blob.range(x_off + g.off[4], ExpertGeom::suh_bytes(&g.up));
                exl3::had_in(&sc.fcur_n, &suh, &sc.xh, g.up.k, stream)?;
                let trel = blob.range(x_off + g.off[3], g.up.trel_bytes());
                exl3::gemv_m1(&trel, &sc.xh, &sc.t, g.up.k, g.up.n, g.up.rate, g.up.nky, stream)?;
                let svh = blob.range(x_off + g.off[5], ExpertGeom::svh_bytes(&g.up));
                exl3::had_out(&sc.t, &svh, &gu_u, g.up.n, g.up.nky, g.up.n, stream)?;
            }
        }
        let gpu = PROF_GPU.load(std::sync::atomic::Ordering::Relaxed);
        if gpu {
            ev_gu_t.record(stream)?;
        }
        // hidden = situ(gate, up) for all 8 slots, then the down projections
        exl3::situ_pair(&sc.gu, None, &sc.hid, situ_beta, situ_linear_beta, 1152, 8, stream)?;
        for wait in [false, true] {
            if wait {
                stream.wait_event(&pool.ev_dn)?;
            }
            for (sl, &eid) in ids.iter().enumerate() {
                let eix = usize::try_from(eid).unwrap_or(0);
                if miss_ids.contains(&(u32::try_from(eix).unwrap_or(u32::MAX))) != wait {
                    continue;
                }
                let g = pool.geom[layer_ix][eix];
                let host = slots[sl] == inkwell_pager::NONE;
                let x_off = if host { g.host_off } else { slots[sl] as usize * stride };
                let blob = if host { &pool.host[layer_ix] } else { &pool.cache };
                let hid_s = erng(&sc.hid, sl * 1152, 1152);
                let suh = blob.range(x_off + g.off[7], ExpertGeom::suh_bytes(&g.down));
                exl3::had_in(&hid_s, &suh, &sc.xh, g.down.k, stream)?;
                let trel = blob.range(x_off + g.off[6], g.down.trel_bytes());
                exl3::gemv_m1(&trel, &sc.xh, &sc.t, g.down.k, g.down.n, g.down.rate, g.down.nky, stream)?;
                let svh = blob.range(x_off + g.off[8], ExpertGeom::svh_bytes(&g.down));
                exl3::had_out(&sc.t, &svh, &erng(&sc.dn, sl * 2304, 2304), 2304, g.down.nky, 2304, stream)?;
            }
        }
        if gpu {
            ev_dn_t.record(stream)?;
        }
        exl3::expert_wsum(&sc.dn, w8, None, &sc.moe_out, 2304, 8, stream)?;
        pool.ev_cd.record(stream)?;
        Ok(())
    }

    // -- token stepping -------------------------------------------------------

    /// Process one token (embedding -> 48 visits, optional head).
    /// Returns the softcapped logits when `head` is [`Head::Yes`].
    ///
    /// # Errors
    /// CUDA failures or context exhaustion.
    fn feed(&mut self, id: u32, head: Head) -> Result<Option<Vec<f32>>> {
        let cap = self.kv_cap.iter().copied().fold(self.max_ctx, usize::min);
        if !position_fits_context(cap, self.cfg.ctx_train as usize, self.pos as usize) {
            return Err(Error::Invalid("context exhausted".into()));
        }
        // embedding row -> f32 -> rms x tok_norm (host, once per token)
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
        Self::h2d(&mut self.up, &self.stream, &[(self.sc.cur, f32_bytes(&cur))])?;
        self.block_slots.clear();
        self.bank_next = 0;
        self.bank_out_ix = 0;

        // position scalar for the KV appends
        let ipos = self.pos.to_le_bytes().to_vec();
        Self::h2d(&mut self.up, &self.stream, &[(self.sc.pos_dev, ipos)])?;

        // whole-token graph: all 48 visits replay with one host launch, the
        // head stays a plain segment behind it. The full-logits head
        // (`Head::Yes`) keeps the legacy loop: its sampler path is not on
        // the decode fast path.
        if self.loopcd.is_none() && self.token_graph_ok() && head != Head::Yes {
            self.feed_token(head)?;
            return Ok(None);
        }

        self.visit_loop(head)?;

        let logits = match head {
            Head::Yes => Some(self.head()?),
            Head::Greedy => {
                self.greedy_id = self.head_argmax()?;
                None
            }
            Head::No => None,
        };
        // drain the pump before the next token reuses the ring slots: the
        // head paths synchronized the stream, so every pending readback has
        // fired; stateless feeds synchronize here instead (prefill is a few
        // tokens, so the syncs are noise)
        if FUSED_MOE.load(std::sync::atomic::Ordering::Relaxed) {
            if head == Head::No {
                self.stream.synchronize()?;
            }
            self.drain_route_pump()?;
        }
        self.pos += 1;
        self.up.ring.reset();
        self.down.reset();
        Ok(logits)
    }

    /// The 48-visit token loop: loop-pass prelude/bank bookkeeping, the
    /// pass>=2 message mixes, and one visit per entry. Shared by the legacy
    /// per-visit path and the whole-token capture.
    ///
    /// # Errors
    /// CUDA failures or a corrupted scratch layout.
    fn visit_loop(&mut self, head: Head) -> Result<()> {
        let mut loop_entered = false;
        for (v, (layer, pass)) in self.visits.clone().into_iter().enumerate() {
            if pass >= 1 && layer == self.cfg.loop_start {
                if !loop_entered {
                    // snapshot taken after the pre-loop layers, before loop pass 1
                    self.d2d(&self.sc.prelude, &self.sc.cur, 2304)?;
                    self.prelude_slots = self.block_slots.clone();
                    loop_entered = true;
                }
                if pass >= 2 {
                    // later loop passes restart from the prelude and mix in the
                    // blocks the previous pass pushed past this layer
                    let k = self.bank_out_ix % 6;
                    self.bank_out_ix += 1;
                    self.bank_slots = self.block_slots[self.prelude_slots.len() + 1..].to_vec();
                    self.d2d(&erng(&self.sc.bank_outs, k * 2304, 2304), &self.sc.cur, 2304)?;
                    self.d2d(&self.sc.cur, &self.sc.prelude, 2304)?;
                    self.block_slots = self.prelude_slots.clone();
                    self.bank_out_active = Some(k);
                }
            }
            let msgs = if pass >= 2 {
                let i = (layer - self.cfg.loop_start) as usize;
                // packed layout: layer i owns columns [4i, 4i+4); the four
                // msg queries are consecutive rows, so one qcols=4 launch
                // covers them (the mix kernel's grid.y fans the columns out)
                let rows: Vec<*const f32> = self
                    .bank_slots
                    .iter()
                    .map(|&s| unsafe { self.sc.bank.as_f32().add(s * 2304).cast_const() })
                    .chain(std::iter::once(unsafe {
                        self.sc.bank_outs
                            .as_f32()
                            .add(self.bank_out_active.unwrap_or(0) * 2304)
                            .cast_const()
                    }))
                    .collect();
                let (qoff, _) = self.ws.g_msg_query(4 * i);
                ink::mix_ptrs(
                    &rows,
                    &erng(&self.ws.glue_dev, qoff, 4 * 2304),
                    &self.sc.msgs,
                    2304,
                    rows.len(),
                    4,
                    1.0 / (2304f32).sqrt(),
                    &self.stream,
                )?;
                true
            } else {
                false
            };
            self.visit(layer, v, v, msgs)?;
            if pass > 0 && layer + 1 == self.cfg.loop_end {
                self.loopcd_boundary(pass, head)?;
            }
        }
        Ok(())
    }

    /// Whole-token graph path: launch (first greedy token: capture) the
    /// single graph holding all 48 visits, then run the head as today. The
    /// graph is captured once and replayed every token: the visit sequence
    /// is deterministic (block-ring slots, mix tables and row pointers are
    /// pure functions of the visit index), and the per-token values — the
    /// residual row, the position and the live `n_kv`/`tau`/SWA window —
    /// flow through device memory the graph reads at execution.
    ///
    /// # Errors
    /// CUDA failures or a corrupted scratch layout.
    fn feed_token(&mut self, head: Head) -> Result<()> {
        let greedy = head == Head::Greedy;
        let graph_slot = usize::from(greedy);
        self.stage_visit_scalars();
        let exec = if let Some(exec) = self.token_exec[graph_slot] {
            exec
        } else {
            sys::graph_begin_capture(self.stream.raw())?;
            self.token_mode = true;
            self.capturing_visit = true;
            let built = self
                .visit_loop(Head::No)
                .and_then(|()| if greedy { self.capture_head_tail() } else { Ok(()) });
            self.token_mode = false;
            self.capturing_visit = false;
            match built {
                Ok(()) => {}
                Err(e) => {
                    // unwind the partial capture; its topology is discarded
                    if let Ok(g) = sys::graph_end_capture(self.stream.raw()) {
                        // SAFETY: the captured topology, owned here.
                        unsafe {
                            sys::graph_destroy(g);
                        }
                    }
                    return Err(e);
                }
            }
            let graph = sys::graph_end_capture(self.stream.raw())?;
            let exec = sys::graph_instantiate(graph);
            // SAFETY: the topology is owned by the instantiated executable now.
            unsafe {
                sys::graph_destroy(graph);
            }
            let exec = exec?;
            self.token_slots = self.block_slots.clone();
            self.token_exec[graph_slot] = Some(exec);
            exec
        };
        // one bulk H2D per token: every visit's mix table + scalars; the
        // graph's kernels dereference their own slice, so the per-visit
        // copies that used to serialize the token stream are gone. On the
        // capture token this lands after end_capture and before the launch;
        // the loop wrote the tables while capturing (nothing executed).
        sys::memcpy_async(
            self.mix_dev.as_ptr().cast(),
            self.stage.src(ST_MIX).cast(),
            48 * ST_MIX_SLICE,
            sys::MEMCPY_H2D,
            self.stream.raw(),
        )?;
        sys::memcpy_async(
            self.tok_dev.as_ptr().cast(),
            self.stage.src(ST_VSCALAR).cast(),
            48 * ST_VSLICE,
            sys::MEMCPY_H2D,
            self.stream.raw(),
        )?;
        sys::graph_launch(exec, self.stream.raw())?;
        // a replay skips the loop's host bookkeeping; the visit sequence is
        // deterministic, so the head's mix rows are the captured token's
        self.block_slots = self.token_slots.clone();
        // Both graph variants reuse one pinned staging arena. Complete
        // the replay before the next token can overwrite or reset it.
        self.stream.synchronize()?;
        if greedy {
            let arg = self.stage.read_f32(ST_ARG, 1);
            self.greedy_id = f32::to_bits(arg[0]);
        }
        self.pos += 1;
        self.up.ring.reset();
        self.down.reset();
        Ok(())
    }

    /// The head tail captured into the whole-token graph: output mix, final
    /// norm, unembed, softcap, device argmax, staged id readback. The
    /// caller syncs and reads `ST_ARG` after the graph executes.
    fn capture_head_tail(&mut self) -> Result<()> {
        self.head_mix_norm()?;
        self.head_unembed()?;
        let stream = &self.stream;
        ink::softcap(&self.sc.logits, 201_088, self.cfg.softcap, stream)?;
        kernels::argmax_f32(
            &self.sc.logits,
            &self.sc.arg_id,
            &self.sc.arg_val,
            200_058,
            1,
            stream,
        )?;
        sys::memcpy_async(
            self.stage.dst(ST_ARG).cast(),
            self.sc.arg_id.as_const_ptr().cast(),
            4,
            sys::MEMCPY_D2H,
            stream.raw(),
        )
    }

    /// Write the whole-token graph's per-visit scalar slices (tau | nkv |
    /// kvoff) for the current position: the graph's queued scalar nodes
    /// read pinned staging at execution, one 16 B slice per visit index.
    fn stage_visit_scalars(&mut self) {
        let pos = self.pos;
        for (v, &(layer, _)) in self.visits.iter().enumerate() {
            let is_swa = !self.cfg.is_full_attn(layer);
            let n_kv: usize = if is_swa {
                ((pos as usize) + 1).min(self.cfg.swa as usize)
            } else {
                pos as usize + 1
            };
            let vs = ST_VSCALAR + v * ST_VSLICE;
            if !is_swa {
                #[expect(clippy::cast_precision_loss, reason = "positions stay below 2^24, exact in f32")]
                let p = pos.max(8192) as f32;
                let tau = 1.0 + 0.1 * (p / 8192.0).ln();
                self.stage.write_f32(vs, &[tau]);
            }
            self.stage.write_u32(vs + 4, u32::try_from(n_kv).unwrap_or(u32::MAX));
            if is_swa {
                let kv_off = swa_window_start(pos as usize, n_kv) * 256;
                self.stage.write_u32(vs + 8, u32::try_from(kv_off / 256).unwrap_or(u32::MAX));
            }
        }
    }

    /// Whole-token graph eligibility: the fully device-resident fused path,
    /// where every per-visit host decision is either deterministic
    /// bookkeeping or lives behind a device scalar, and the per-visit graph
    /// branch (whose event records would poison a capture) owns the visits.
    fn token_graph_ok(&self) -> bool {
        fused_dev_pager()
            && self.pool.n_slots <= 2048
            && inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().graph_policy.graphs)
            && inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().graph_policy.visit_graph)
            && inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().graph_policy.token_graph)
    }

    /// Output head: output mix, final norm, unembed gemv, softcap, D2H.
    fn head(&mut self) -> Result<Vec<f32>> {
        self.head_logits()?;
        let pin = Self::d2h(&mut self.down, &self.stream, &[(&self.sc.logits, 200_058)])?;
        Ok(f32s(&pin.as_slice()[..200_058 * 4]))
    }

    /// Output head up to the softcapped logits on device.
    fn head_logits(&mut self) -> Result<()> {
        let tp = Instant::now();
        if let Some(s) = self.loopcd.as_ref().filter(|s| s.cfg.mode != crate::loopcd::Mode::Hidden) {
            let reference_logits = s.logits;
            let rows = (0..s.rows)
                .map(|i| erng(&s.snapshot, i * 2304, 2304).as_const_ptr().cast())
                .collect::<Vec<_>>();
            self.head_mix_norm_rows(&rows)?;
            self.head_unembed()?;
            self.d2d(&reference_logits, &self.sc.logits, 201_088)?;
        }
        self.head_mix_norm()?;
        self.head_unembed()?;
        if let Some(s) = self.loopcd.as_ref().filter(|s| s.cfg.mode != crate::loopcd::Mode::Hidden) {
            let weight = (s.cfg.mode == crate::loopcd::Mode::Adaptive).then_some(&s.weight);
            ink::loopcd(&self.sc.logits, &s.logits, s.mask.as_ref(), weight, 200_058,
                s.cfg.omega, false, &self.stream)?;
        }
        ink::softcap(&self.sc.logits, 201_088, self.cfg.softcap, &self.stream)?;
        acc(&T_HEAD, tp);
        Ok(())
    }

    /// Unembed through the `sf_ch2` fused GEMV core when the rate is covered
    /// (kk in 3..=8 or 10): the runtime `gemv_m1`+`had_out` chain runs this
    /// 201088-column projection well under the memory bandwidth the trellis
    /// read allows, and the fused core closes most of that gap. The
    /// counters start zeroed once and the kernel self-resets them.
    fn head_unembed(&mut self) -> Result<()> {
        let ue = &self.ws.unembed;
        let kk = i32::from(ue.rate.ka) * 2 + i32::from(ue.rate.halfk);
        if inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().projection_policy.head_sf2)
            && ((3..=8).contains(&kk) || kk == 10)
        {
            exl3::had_in(&self.sc.cur_h, &ue.suh, &self.sc.xh, ue.k, &self.stream)?;
            exl3::dense_gemv_sf_ch2(
                &ue.trel,
                &self.sc.xh,
                &ue.svh,
                &self.sc.logits,
                &erng(&self.sc.t, 0, ue.n),
                &self.sc.head_ctr,
                ue.k,
                ue.n,
                ue.rate,
                1,
                &self.stream,
            )?;
            return Ok(());
        }
        self.ws
            .unembed
            .forward(&self.sc.cur_h, &self.sc.xh, &self.sc.t, &self.sc.logits, &self.stream)
    }

    /// Output mix over the block ring + residual, then the final norm, into
    /// `cur_h` on device.
    fn head_mix_norm(&mut self) -> Result<()> {
        let rows = self.mix_rows();
        self.head_mix_norm_rows(&rows)
    }

    fn head_mix_norm_rows(&self, rows: &[*const f32]) -> Result<()> {
        let (out_query_off, _) = self.ws.g_output_query();
        let (out_norm_off, _) = self.ws.g_out_norm();
        ink::mix_ptrs(
            rows,
            &erng(&self.ws.glue_dev, out_query_off, 2304),
            &self.sc.cur_h,
            2304,
            rows.len(),
            1,
            1.0 / (2304f32).sqrt(),
            &self.stream,
        )?;
        kernels::rmsnorm_f32(
            &self.sc.cur_h,
            &erng(&self.ws.glue_dev, out_norm_off, 2304),
            &self.sc.cur_h,
            1,
            2304,
            1e-6,
            &self.stream,
        )
    }

    /// Output head with the argmax taken on device (one 8 B readback instead
    /// of the 782 KB logits download). Ties go to the lowest index, the
    /// `argmax_f32` kernel contract.
    fn head_argmax(&mut self) -> Result<u32> {
        let tp = Instant::now();
        if self.loopcd.is_some() {
            self.head_logits()?;
            self.stage_argmax(200_058)?;
        } else {
            self.head_mix_norm()?;
            self.run_seg(u32::MAX, |s| s.seg_head_build(200_058))?;
        }
        self.stream.synchronize()?;
        let arg = self.stage.read_f32(ST_ARG, 1);
        acc(&T_HEAD, tp);
        Ok(f32::to_bits(arg[0]))
    }

    fn loopcd_boundary(&mut self, pass: u32, head: Head) -> Result<()> {
        let Some(s) = &self.loopcd else { return Ok(()); };
        let hidden = s.cfg.mode == crate::loopcd::Mode::Hidden;
        if pass == s.cfg.reference + 1 {
            if hidden {
                self.d2d(&erng(&s.snapshot, 0, 2304), &self.sc.cur, 2304)?;
            } else if head != Head::No {
                for (i, &slot) in self.block_slots.iter().enumerate() {
                    self.d2d(&erng(&s.snapshot, i * 2304, 2304),
                        &erng(&self.sc.bank, slot * 2304, 2304), 2304)?;
                }
                self.d2d(&erng(&s.snapshot, self.block_slots.len() * 2304, 2304),
                    &self.sc.cur, 2304)?;
                self.loopcd.as_mut().expect("LoopCD enabled").rows = self.block_slots.len() + 1;
            }
        }
        let s = self.loopcd.as_ref().expect("LoopCD enabled");
        if hidden && pass == self.cfg.n_loop && pass != s.cfg.reference + 1 {
            ink::loopcd(&self.sc.cur, &erng(&s.snapshot, 0, 2304), None, None, 2304,
                s.cfg.omega, true, &self.stream)?;
        }
        Ok(())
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
    /// token (device `argmax_f32`: ties to the lowest index).
    ///
    /// # Errors
    /// Any forward or CUDA failure.
    pub fn step_greedy(&mut self, id: u32) -> Result<u32> {
        self.feed(id, Head::Greedy)?;
        Ok(self.greedy_id)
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
    ///
    /// # Panics
    /// On a CUDA failure while zeroing the device conv states.
    pub fn reset(&mut self) {
        self.pos = 0;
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
        self.stream.synchronize().expect("conv state memset sync");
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

    /// Expert-pool diagnostics: `(slots, slot_stride bytes, hits, misses,
    /// H2D bytes staged since load)`. The device pager keeps hits/misses and
    /// fill bytes in device counters, read synchronously here.
    #[must_use]
    pub fn pool_stats(&self) -> (usize, usize, u64, u64, u64) {
        if fused_dev_pager() && self.pool.n_slots <= 2048 {
            let mut hm = [0u8; 16];
            let mut fb = [0u8; 8];
            // the copies block until the device counters land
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



impl InklingEngine {
    pub(crate) fn runtime_summary(&self) -> crate::RuntimeSummary {
        crate::RuntimeSummary {
            mtp_drafts: 0, graphs_enabled: self.token_graph_ok(), kv_mode: "swa_ring",
            experts_resident: self.pool.host.iter().zip(&self.pool.geom)
                .filter(|(host, _)| !host.is_empty()).map(|(_, geom)| geom.len()).sum(),
            experts_total: self.pool.geom.iter().map(|geom| geom.len()).sum(),
            host_ram_mode: "pinned".into(),
        }
    }
}
