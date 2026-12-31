use std::path::Path;
use inkwell_core::{Error, Result};
use inkwell_cuda::{exl3, sys, CudaStream, DeviceSlice, PinnedRing};
use inkwell_st::ModelDir;
use crate::lora::{LoraAttach, LoraW};

/// bf16 2-byte slice to f32 (exact widening).
#[must_use]
pub fn bf16_to_f32(src: &[u8]) -> Vec<f32> {
    src.as_chunks::<2>().0.iter()
        .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
        .collect()
}
/// Pack a bf16 byte stream (element pairs) into the `u32` word layout that
/// `inkwell_kv_sconv` reads: element `2i` in the low half, `2i+1` in the high.
pub(super) fn pack_bf16_words(src: &[u8]) -> Vec<u8> {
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
pub(super) fn erng(d: &DeviceSlice, elem_off: usize, elems: usize) -> DeviceSlice {
    d.range(elem_off * 4, elems * 4)
}

pub(super) fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

// EXL3 weight handle

/// Map an `Exl3K` to the kernel rate plus the gemv k-split for its tile rows.
pub(super) fn rate_of(k: inkwell_core::Exl3K) -> exl3::Rate {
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
pub(super) fn nky_of(k: usize) -> usize {
    usize::from(k / 16 >= 128) + 1
}

/// One uploaded EXL3 weight: device trellis + fp16 scales + geometry.
#[derive(Debug)]
pub(super) struct Exl3W {
    pub(super) trel: DeviceSlice,
    pub(super) suh: DeviceSlice,
    pub(super) svh: DeviceSlice,
    pub(super) k: usize,
    pub(super) n: usize,
    pub(super) rate: exl3::Rate,
    pub(super) nky: usize,
    /// unmerged adapter delta; the call sites add it after the projection
    pub(super) lora: Option<LoraW>,
}

impl Exl3W {
    pub(super) fn load(md: &ModelDir, base: &str, up: &mut Up, lora: &mut LoraAttach) -> Result<Self> {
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
        let lora = match lora.claim(base, k, n)? {
            Some(pair) => {
                let down = up.upload(&f32_bytes(&pair.a))?;
                Some(pair.on_device(down, up.upload(&f32_bytes(&pair.b))?))
            }
            None => None,
        };
        Ok(Self { trel, suh, svh, k, n, rate, nky, lora })
    }

    /// `had_in` -> gemv -> `had_out` for one row. `xh`/`t` are shared scratch
    /// (`t` sized for the largest `nky * n` in the model). The adapter delta
    /// is left to the caller, which shares it with the fused paths.
    pub(super) fn forward(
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

// pinned transfer helpers

/// Free the page-cache pages of the checkpoint shards immediately. The
/// checkpoint is read through mmaps; under a tight cgroup `memory.high` the
/// mapped shards fill the cap, the reclaimer swaps out the loader's own heap,
/// and the run livelocks in swap-in/reclaim storms (kernel time ~1.4 cores,
/// disk reads ~2 MB/min). `madvise(DONTNEED)` only zaps our PTEs — the pages
/// stay charged until the reclaimer runs, which never happens fast enough.
/// `POSIX_FADV_DONTNEED` on a fresh fd drops the clean pages right away, so
/// the mapped footprint stays near zero throughout the load.
pub(super) fn drop_shard_cache(dir: &Path) {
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
pub(super) struct Up {
    pub(super) ring: PinnedRing,
    pub(super) stream: CudaStream,
    /// Device buffers uploaded by this helper, freed on drop.
    owned: Vec<DeviceSlice>,
}

impl Up {
    pub(super) fn new(stream: CudaStream) -> Result<Self> {
        Ok(Self { ring: PinnedRing::new(32 << 20, 8 << 20)?, stream, owned: Vec::new() })
    }

    /// Allocate device memory and copy `bytes` into it (stream-ordered,
    /// synchronized before return so the slice is safe to hand to kernels).
    pub(super) fn upload(&mut self, bytes: &[u8]) -> Result<DeviceSlice> {
        let len = bytes.len().max(256);
        let ptr = sys::malloc(len)?;
        let slice = unsafe { DeviceSlice::from_raw(ptr.cast(), len) };
        // Register before the fallible copies so an upload error still frees it.
        self.owned.push(slice);
        let mut off = 0usize;
        while off < bytes.len() {
            let n = (bytes.len() - off).min(8 << 20);
            let mut pin = self.ring.alloc(n)?;
            pin.as_mut_slice()[..n].copy_from_slice(&bytes[off..off + n]);
            unsafe {
                sys::memcpy_async(
                    slice.as_ptr().add(off).cast(),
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
        Ok(slice)
    }

    /// Snapshot the current allocation watermark so a speculative upload batch
    /// can release its device memory on fallback.
    pub(super) fn mark(&self) -> usize {
        self.owned.len()
    }

    /// Free every device buffer uploaded since `mark`.
    pub(super) fn rollback(&mut self, mark: usize) {
        if mark >= self.owned.len() {
            return;
        }
        let _ = self.stream.synchronize();
        for slice in self.owned.drain(mark..) {
            // SAFETY: each slice came from `sys::malloc` in `upload`.
            unsafe { sys::free(slice.as_ptr().cast()) };
        }
    }
}

impl Drop for Up {
    fn drop(&mut self) {
        // Drain the upload stream before freeing device buffers it may have
        // written to.
        let _ = self.stream.synchronize();
        for slice in self.owned.drain(..) {
            // SAFETY: each slice came from `sys::malloc` in `upload`.
            unsafe { sys::free(slice.as_ptr().cast()) };
        }
    }
}

/// One expert projection's shape: `k` inputs, `n` outputs, trellis rate and
/// the gemv k-split.
#[derive(Debug, Clone, Copy)]
pub(super) struct ProjGeom {
    pub(super) k: usize,
    pub(super) n: usize,
    pub(super) rate: exl3::Rate,
    pub(super) nky: usize,
}

impl ProjGeom {
    pub(super) fn trel_bytes(&self) -> usize {
        (self.k / 16) * (self.n / 16) * self.rate.words() * 4
    }
}

/// Byte layout of one expert blob, identical in the pinned host copy and in
/// a pool slot: `[gate.trel|gate.suh|gate.svh|up.trel|up.suh|up.svh|down.…]`.
/// Rates can differ per expert within a layer (mixed-bitrate down proj), so
/// geometry is per expert, not per layer.
#[derive(Debug, Clone, Copy)]
pub(super) struct ExpertGeom {
    pub(super) gate: ProjGeom,
    pub(super) up: ProjGeom,
    pub(super) down: ProjGeom,
    /// byte offsets of `[gate.trel, gate.suh, gate.svh, up.trel, up.suh,
    /// up.svh, down.trel, down.suh, down.svh]`
    pub(super) off: [usize; 9],
    /// byte offset of the down projection (gate|up prefix length)
    pub(super) down_off: usize,
    /// byte offset of this expert's blob inside its layer's pinned host blob
    pub(super) host_off: usize,
    /// total blob bytes
    pub(super) bytes: usize,
}

impl ExpertGeom {
    pub(super) fn suh_bytes(p: &ProjGeom) -> usize {
        p.k * 2
    }
    pub(super) fn svh_bytes(p: &ProjGeom) -> usize {
        p.n * 2
    }
}

/// A bf16 weight kept in the packed-pair layout `kv_sconv` reads.
#[derive(Debug)]
pub(super) struct PackedW {
    pub(super) dev: DeviceSlice,
    #[allow(dead_code, reason = "layout documentation")]
    pub(super) rows: usize,
    #[allow(dead_code, reason = "layout documentation")]
    pub(super) cols2: usize,
}


/// Host-side per-layer glue weights.
#[derive(Debug)]
pub(super) struct LayerGlue {
    pub(super) attn_norm: Vec<f32>,
    pub(super) q_inp_norm: Vec<f32>,
    pub(super) k_inp_norm: Vec<f32>,
    pub(super) v_inp_norm: Vec<f32>,
    pub(super) ffn_norm: Vec<f32>,
    /// `attn_queries.{il-1}`: [2304] (SWA) or [3*2304] (full-attn layers).
    pub(super) attn_query: Vec<f32>,
    /// `attn_res.mlp_queries.{il}`.
    pub(super) ffn_query: Vec<f32>,
    /// per-layer router gate, packed [128][1152 pairs]
    pub(super) gate_inp: PackedW,
    pub(super) attn_post: Vec<f32>,
    pub(super) ffn_post: Vec<f32>,
    /// device copy of `gate_bias` for the fused router
    pub(super) gate_bias_dev: DeviceSlice,
    /// device copies for the fused `attn_qkvr_prep` kernel
    pub(super) k_conv_dev: DeviceSlice,   // [4096] taps
    pub(super) v_conv_dev: DeviceSlice,   // [4096]
    pub(super) q_clip_dev: DeviceSlice,   // [3072] per-channel clip scales
    pub(super) rel_clip_dev: DeviceSlice, // [384]
    pub(super) sink_bf16: DeviceSlice,    // [24][2304] raw bf16 sink weights
    pub(super) rel_bf16: DeviceSlice,     // [1024][16] raw bf16, dist-major
}

/// All model weights.
pub(super) struct Ws {
    pub(super) exl3: Vec<[Exl3W; 6]>, // per layer: wq wk wv rel wo gate
    pub(super) glue: Vec<LayerGlue>,
    pub(super) ctrl_down: Vec<[PackedW; 4]>,           // loop layer (0..12), ctrl q/k/v/ffn
    pub(super) ctrl_gf: Vec<[(PackedW, PackedW); 4]>,  // (gain, forget) packed [2304][32 pairs] each
    pub(super) tok_norm: Vec<f32>,
    pub(super) out_norm: Vec<f32>,
    pub(super) unembed: Exl3W,
    pub(super) embed: memmap2::Mmap,
    pub(super) embed_off: usize,
    pub(super) output_query: Vec<f32>,
    pub(super) msg_query: Vec<f32>, // [2304][48]: col j of col j
    pub(super) kconv_proj: Vec<Option<PackedW>>, // conv layers only, [32][1152 pairs] ×2
    pub(super) vconv_proj: Vec<Option<PackedW>>,
    /// One packed f32 device blob of the host-side glue weights the decode
    /// chain reads per visit (device-resident norms, conv taps, mix queries).
    /// Layout, in f32 units: per layer `l` at `l * LAYER_STRIDE`:
    /// `[attn_post 4*2304 | ffn_post 4*2304 | ffn_norm | q_inp_norm |
    /// k_inp_norm | v_inp_norm | attn_norm | attn_query 3*2304 | ffn_query]`,
    /// then the tail at `NL * LAYER_STRIDE`: `[out_norm | output_query |
    /// tok_norm | msg_query 4*NL']` (NL' = 48 msg rows).
    pub(super) glue_dev: DeviceSlice,
}

/// f32 stride of one layer's block in [`Ws::glue_dev`].
pub(super) const GLUE_LAYER_STRIDE: usize = 2304 * 17;
/// Inkling-2-Mini layer count (the visit count is 2x this).
pub(super) const GLUE_N_LAYER: usize = 24;
/// f32 offset of the tail block in [`Ws::glue_dev`].
pub(super) const GLUE_TAIL: usize = GLUE_N_LAYER * GLUE_LAYER_STRIDE;

#[allow(clippy::unused_self, reason = "the glue accessors read as methods at every call site")]
impl Ws {
    pub(super) fn g_attn_post(&self, l: usize) -> (usize, usize) {
        (l * GLUE_LAYER_STRIDE, 4 * 2304)
    }
    pub(super) fn g_ffn_post(&self, l: usize) -> (usize, usize) {
        (l * GLUE_LAYER_STRIDE + 4 * 2304, 4 * 2304)
    }
    pub(super) fn g_ffn_norm(&self, l: usize) -> (usize, usize) {
        (l * GLUE_LAYER_STRIDE + 8 * 2304, 2304)
    }
    pub(super) fn g_q_inp(&self, l: usize) -> (usize, usize) {
        (l * GLUE_LAYER_STRIDE + 9 * 2304, 2304)
    }
    pub(super) fn g_k_inp(&self, l: usize) -> (usize, usize) {
        (l * GLUE_LAYER_STRIDE + 10 * 2304, 2304)
    }
    pub(super) fn g_v_inp(&self, l: usize) -> (usize, usize) {
        (l * GLUE_LAYER_STRIDE + 11 * 2304, 2304)
    }
    pub(super) fn g_attn_norm(&self, l: usize) -> (usize, usize) {
        (l * GLUE_LAYER_STRIDE + 12 * 2304, 2304)
    }
    pub(super) fn g_attn_query(&self, l: usize) -> (usize, usize) {
        (l * GLUE_LAYER_STRIDE + 13 * 2304, 3 * 2304)
    }
    pub(super) fn g_ffn_query(&self, l: usize) -> (usize, usize) {
        (l * GLUE_LAYER_STRIDE + 16 * 2304, 2304)
    }
    pub(super) fn g_out_norm(&self) -> (usize, usize) {
        (GLUE_TAIL, 2304)
    }
    pub(super) fn g_output_query(&self) -> (usize, usize) {
        (GLUE_TAIL + 2304, 2304)
    }
    pub(super) fn g_msg_query(&self, row: usize) -> (usize, usize) {
        (GLUE_TAIL + 3 * 2304 + row * 2304, 2304)
    }
}

pub(super) fn rd_bf16(md: &ModelDir, name: &str) -> Result<Vec<f32>> {
    let t = md
        .tensor(name)
        .ok_or_else(|| Error::Format(format!("missing tensor {name}")))?;
    Ok(bf16_to_f32(md.data(t)?))
}

pub(super) fn rd_f32(md: &ModelDir, name: &str) -> Result<Vec<f32>> {
    let t = md
        .tensor(name)
        .ok_or_else(|| Error::Format(format!("missing tensor {name}")))?;
    let d = md.data(t)?;
    Ok(d.as_chunks::<4>().0.iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

pub(super) fn rd_packed(md: &ModelDir, name: &str, up: &mut Up, rows: usize, cols2: usize) -> Result<PackedW> {
    let t = md
        .tensor(name)
        .ok_or_else(|| Error::Format(format!("missing tensor {name}")))?;
    let d = md.data(t)?;
    let packed = pack_bf16_words(d);
    Ok(PackedW { dev: up.upload(&packed)?, rows, cols2 })
}

/// `[4][ch]` tap-major to `[ch][4]` tap-fastest.
pub(super) fn transpose_taps(v: &[f32], ch: usize) -> Vec<f32> {
    let mut out = vec![0f32; ch * 4];
    for t in 0..4 {
        for c in 0..ch {
            out[c * 4 + t] = v[t * ch + c];
        }
    }
    out
}
