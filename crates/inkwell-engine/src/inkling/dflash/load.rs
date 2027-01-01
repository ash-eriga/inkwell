//! `DFlash` 2 weight layout and loader (`dflash2.safetensors`).

use std::path::Path;
use std::sync::OnceLock;

use inkwell_core::{Error, Result};
use inkwell_cuda::inkling::spec::{DflashQ4, DFLASH_MAX_ROWS as ROWS, DFLASH_TOPK_PARTS};
use inkwell_cuda::{sys, CudaStream, DeviceSlice};
use memmap2::Mmap;

use super::super::mtp::{StFile, LOGITS_PAD};
use super::super::scratch::{OwnedAllocs, OwnedPinned};
use super::super::weights::{f32_bytes, Up};
use super::{
    CODEBOOK_ROWS, CONV_COEF, FF, H, HD, NH, NKV, N_LAYERS, SEL_RANK, TOP_K, WINDOW,
};

/// Q4 group-128 matrix `[n][k]`: packed nibbles plus FP16 group scales.
pub(super) struct Q4W {
    pub(super) qdata: DeviceSlice,
    pub(super) scales: DeviceSlice,
    pub(super) k: usize,
    pub(super) n: usize,
}

impl Q4W {
    pub(super) fn view(&self) -> DflashQ4<'_> {
        DflashQ4 { qdata: &self.qdata, scales: &self.scales, k: self.k, n: self.n }
    }
}

pub(super) struct DFlashLayer {
    pub(super) q: Q4W,
    pub(super) k: Q4W,
    pub(super) v: Q4W,
    pub(super) o: Q4W,
    pub(super) gate: Q4W,
    pub(super) up: Q4W,
    pub(super) down: Q4W,
    /// FP16 `[CONV_COEF][H]` dynamic-kernel projections.
    pub(super) ac_proj: DeviceSlice,
    pub(super) mc_proj: DeviceSlice,
    /// F32 `[2][2][H]` static kernels.
    pub(super) ac_base: DeviceSlice,
    pub(super) mc_base: DeviceSlice,
    pub(super) in_ln: DeviceSlice,
    pub(super) post_ln: DeviceSlice,
    pub(super) q_norm: DeviceSlice,
    pub(super) k_norm: DeviceSlice,
    /// FP16 `[cap][NKV][HD]` context rings.
    pub(super) kc: DeviceSlice,
    pub(super) vc: DeviceSlice,
}

/// Device scratch shared by the context append and the block pass, which
/// never overlap. Row buffers hold [`ROWS`] rows.
pub(super) struct Scratch {
    pub(super) xq: DeviceSlice,
    pub(super) xs: DeviceSlice,
    pub(super) pack: DeviceSlice,
    /// Block input: the anchor row, then mask rows that persist across drafts
    /// (see [`DFlashDrafter::mask_rows`]). Nothing else may write here.
    pub(super) x: DeviceSlice,
    pub(super) res: DeviceSlice,
    pub(super) h: DeviceSlice,
    pub(super) conv: DeviceSlice,
    pub(super) cf: DeviceSlice,
    pub(super) q: DeviceSlice,
    pub(super) k: DeviceSlice,
    pub(super) v: DeviceSlice,
    pub(super) att: DeviceSlice,
    pub(super) o: DeviceSlice,
    pub(super) act: DeviceSlice,
    pub(super) hid: DeviceSlice,
    /// EXL3 scratch for the target unembed.
    pub(super) xh: DeviceSlice,
    pub(super) t_part: DeviceSlice,
    pub(super) ctr: DeviceSlice,
    pub(super) logits: DeviceSlice,
    pub(super) part_ids: DeviceSlice,
    pub(super) part_vals: DeviceSlice,
    /// Packed `[ids | vals | hidden projection]`, read back in one copy.
    pub(super) sel: DeviceSlice,
}

/// `DFlash` 2 five-layer Q4 block drafter.
pub(in crate::inkling) struct DFlashDrafter {
    pub(super) layers: Vec<DFlashLayer>,
    pub(super) fc: Q4W,
    pub(super) hidden_norm: DeviceSlice,
    pub(super) final_norm: DeviceSlice,
    /// FP16 `[SEL_RANK][H]`.
    pub(super) hidden_proj: DeviceSlice,
    /// Checkpoint mapping that serves the host-only selector codebooks.
    pub(super) st_mmap: Mmap,
    pub(super) pred_off: usize,
    pub(super) succ_off: usize,
    pub(super) sc: Scratch,
    /// Set once the first draft has filled the mask rows of `sc.x`.
    pub(super) mask_rows: OnceLock<()>,
    pub(super) sel_pin: OwnedPinned,
    /// Context ring rows per layer.
    pub(super) cap: usize,
    pub(super) max_nb: usize,
    pub(in crate::inkling) tap_buf: DeviceSlice,
    pub(in crate::inkling) max_b: usize,
    pub(in crate::inkling) ctx_pos: usize,
    pub(in crate::inkling) vram_bytes: usize,
    _allocs: OwnedAllocs,
}

/// Context ring rows: the attention window plus slack for one appended block,
/// or the whole context when that is shorter.
pub(super) fn ring_cap(max_ctx: usize) -> usize {
    (WINDOW + 16).min(max_ctx + 8).max(64)
}

/// Shape-checked uploads that count their device bytes.
struct Loader<'a> {
    st: &'a StFile,
    up: &'a mut Up,
    bytes: usize,
}

impl Loader<'_> {
    fn raw(&mut self, name: &str, dtype: &str, shape: [usize; 2]) -> Result<DeviceSlice> {
        let t = self
            .st
            .tensor(name)
            .ok_or_else(|| Error::Format(format!("dflash2 missing tensor {name}")))?;
        if t.dtype != dtype || t.shape != shape {
            return Err(Error::Format(format!(
                "dflash2 {name}: got {} {:?}, want {dtype} {shape:?}",
                t.dtype, t.shape
            )));
        }
        let s = self.up.upload(self.st.data(t)?)?;
        self.bytes += s.len();
        Ok(s)
    }

    fn q4(&mut self, base: &str, k: usize, n: usize) -> Result<Q4W> {
        Ok(Q4W {
            qdata: self.raw(&format!("{base}.qdata"), "U8", [n, k / 2])?,
            scales: self.raw(&format!("{base}.scales"), "F16", [n, k / 128])?,
            k,
            n,
        })
    }

    fn f32s(&mut self, name: &str, len: usize) -> Result<DeviceSlice> {
        let v = self.st.read_f32(name)?;
        if v.len() != len {
            return Err(Error::Format(format!("dflash2 {name}: {} values, want {len}", v.len())));
        }
        let s = self.up.upload(&f32_bytes(&v))?;
        self.bytes += s.len();
        Ok(s)
    }

    fn layer(&mut self, i: usize, kc: DeviceSlice, vc: DeviceSlice) -> Result<DFlashLayer> {
        let lp = format!("layers.{i}");
        let ap = format!("{lp}.self_attn");
        let mp = format!("{lp}.mlp");
        Ok(DFlashLayer {
            q: self.q4(&format!("{ap}.q_proj"), H, NH * HD)?,
            k: self.q4(&format!("{ap}.k_proj"), H, NKV * HD)?,
            v: self.q4(&format!("{ap}.v_proj"), H, NKV * HD)?,
            o: self.q4(&format!("{ap}.o_proj"), NH * HD, H)?,
            gate: self.q4(&format!("{mp}.gate_proj"), H, FF)?,
            up: self.q4(&format!("{mp}.up_proj"), H, FF)?,
            down: self.q4(&format!("{mp}.down_proj"), FF, H)?,
            ac_proj: self.raw(
                &format!("{lp}.attention_conv.kernel_projection.weight"), "F16", [CONV_COEF, H],
            )?,
            mc_proj: self.raw(
                &format!("{lp}.mlp_conv.kernel_projection.weight"), "F16", [CONV_COEF, H],
            )?,
            ac_base: self.f32s(&format!("{lp}.attention_conv.base_kernel"), 4 * H)?,
            mc_base: self.f32s(&format!("{lp}.mlp_conv.base_kernel"), 4 * H)?,
            in_ln: self.f32s(&format!("{lp}.input_layernorm.weight"), H)?,
            post_ln: self.f32s(&format!("{lp}.post_attention_layernorm.weight"), H)?,
            q_norm: self.f32s(&format!("{ap}.q_norm.weight"), HD)?,
            k_norm: self.f32s(&format!("{ap}.k_norm.weight"), HD)?,
            kc,
            vc,
        })
    }
}

/// Device allocations that count their bytes.
struct Arena<'a> {
    mem: &'a mut OwnedAllocs,
    bytes: usize,
}

impl Arena<'_> {
    fn alloc(&mut self, bytes: usize) -> Result<DeviceSlice> {
        let s = self.mem.alloc_bytes(bytes)?;
        self.bytes += s.len();
        Ok(s)
    }

    /// `n` 4-byte words (f32 or i32).
    fn words(&mut self, n: usize) -> Result<DeviceSlice> {
        self.alloc(n * 4)
    }

    fn scratch(&mut self, max_k: usize) -> Result<Scratch> {
        Ok(Scratch {
            xq: self.alloc(ROWS * 4 * H)?,
            xs: self.words(ROWS * 4 * H / 128)?,
            pack: self.words(ROWS * 4 * H)?,
            x: self.words(ROWS * H)?,
            res: self.words(ROWS * H)?,
            h: self.words(ROWS * H)?,
            conv: self.words(ROWS * H)?,
            cf: self.words(ROWS * CONV_COEF)?,
            q: self.words(ROWS * NH * HD)?,
            k: self.words(ROWS * NKV * HD)?,
            v: self.words(ROWS * NKV * HD)?,
            att: self.words(ROWS * NH * HD)?,
            o: self.words(ROWS * H)?,
            act: self.words(ROWS * FF)?,
            hid: self.words(ROWS * H)?,
            xh: self.words(4 * H)?,
            t_part: self.words(4 * LOGITS_PAD)?,
            ctr: self.words(4096)?,
            logits: self.words(max_k * LOGITS_PAD)?,
            part_ids: self.words(max_k * DFLASH_TOPK_PARTS * TOP_K)?,
            part_vals: self.words(max_k * DFLASH_TOPK_PARTS * TOP_K)?,
            sel: self.words(sel_words(max_k))?,
        })
    }
}

/// Words the selector reads back for `k` proposals.
pub(super) const fn sel_words(k: usize) -> usize {
    k * (2 * TOP_K + SEL_RANK)
}

/// Byte offset of a BF16 `[CODEBOOK_ROWS][SEL_RANK]` codebook in the mapping.
fn codebook_off(st: &StFile, name: &str) -> Result<usize> {
    let t = st
        .tensor(name)
        .ok_or_else(|| Error::Format(format!("dflash2 missing tensor {name}")))?;
    if t.dtype != "BF16" || t.shape != [CODEBOOK_ROWS, SEL_RANK] {
        return Err(Error::Format(format!(
            "dflash2 {name}: unexpected dtype={} shape={:?}",
            t.dtype, t.shape
        )));
    }
    if st.data(t)?.len() != CODEBOOK_ROWS * SEL_RANK * 2 {
        return Err(Error::Format(format!("dflash2 {name}: truncated data")));
    }
    Ok(st.data_start + t.start)
}

impl DFlashDrafter {
    /// Device bytes of the persistent per-layer context rings.
    pub(in crate::inkling) fn context_size_estimate(max_ctx: usize) -> usize {
        N_LAYERS * 2 * ring_cap(max_ctx) * NKV * HD * 2
    }

    /// Conservative load-time VRAM estimate for [`Self::load`].
    pub(in crate::inkling) fn vram_estimate(max_ctx: usize, max_b: usize, _max_nb: usize) -> usize {
        const WEIGHT_BOUND: usize = 236 << 20;
        const SCRATCH_BOUND: usize = 16 << 20;
        WEIGHT_BOUND + SCRATCH_BOUND + Self::context_size_estimate(max_ctx) + 4 * max_b * H * 4
    }

    fn context_planes(&self) -> impl Iterator<Item = &DeviceSlice> {
        self.layers.iter().flat_map(|l| [&l.kc, &l.vc])
    }

    /// Snapshot the persistent context rings into host RAM.
    pub(in crate::inkling) fn save_context(&self, stream: &CudaStream, out: &mut Vec<u8>) -> Result<()> {
        out.resize(self.context_planes().map(DeviceSlice::len).sum(), 0);
        let mut off = 0usize;
        for plane in self.context_planes() {
            let len = plane.len();
            // SAFETY: `out` covers every plane and the sync below completes
            // all transfers before returning.
            unsafe {
                sys::memcpy_async(
                    out.as_mut_ptr().add(off).cast(),
                    plane.as_const_ptr().cast(),
                    len,
                    sys::MEMCPY_D2H,
                    stream.raw(),
                )?;
            }
            off += len;
        }
        stream.synchronize()
    }

    /// Restore a snapshot from [`Self::save_context`], aligning `ctx_pos` to `pos`.
    pub(in crate::inkling) fn restore_context(
        &mut self,
        stream: &CudaStream,
        data: &[u8],
        pos: usize,
    ) -> Result<()> {
        if data.len() != self.context_planes().map(DeviceSlice::len).sum::<usize>() {
            return Err(Error::Invalid("DFlash context snapshot size mismatch".into()));
        }
        let mut off = 0usize;
        for plane in self.context_planes() {
            let len = plane.len();
            // SAFETY: `data` is checked to cover every plane and the sync
            // below completes all transfers before returning.
            unsafe {
                sys::memcpy_async(
                    plane.as_ptr().cast(),
                    data.as_ptr().add(off).cast(),
                    len,
                    sys::MEMCPY_H2D,
                    stream.raw(),
                )?;
            }
            off += len;
        }
        stream.synchronize()?;
        self.ctx_pos = pos;
        Ok(())
    }

    /// Load `model_dir/dflash2.safetensors` for blocks of up to `max_nb` rows.
    /// The selector codebooks stay in host mmap.
    ///
    /// # Errors
    /// Missing `dflash2.safetensors`, unexpected tensor layout, or CUDA OOM.
    pub(in crate::inkling) fn load(
        dir: &Path,
        max_ctx: usize,
        max_b: usize,
        max_nb: usize,
        up: &mut Up,
    ) -> Result<Self> {
        let path = dir.join("dflash2.safetensors");
        if !path.exists() {
            return Err(Error::Format(format!("missing DFlash 2 checkpoint {}", path.display())));
        }
        let st = StFile::open(&path)?;
        let pred_off = codebook_off(&st, "candidate_selector.predecessor_codebook")?;
        let succ_off = codebook_off(&st, "candidate_selector.successor_codebook")?;
        let max_nb = max_nb.clamp(2, ROWS);
        let cap = ring_cap(max_ctx);

        let mut mem = OwnedAllocs::new();
        let mut arena = Arena { mem: &mut mem, bytes: 0 };
        let mut w = Loader { st: &st, up, bytes: 0 };
        let fc = w.q4("fc", 4 * H, H)?;
        let hidden_norm = w.f32s("hidden_norm.weight", H)?;
        let final_norm = w.f32s("norm.weight", H)?;
        let hidden_proj =
            w.raw("candidate_selector.hidden_projection.weight", "F16", [SEL_RANK, H])?;
        let mut layers = Vec::with_capacity(N_LAYERS);
        for i in 0..N_LAYERS {
            let kc = arena.alloc(cap * NKV * HD * 2)?;
            let vc = arena.alloc(cap * NKV * HD * 2)?;
            layers.push(w.layer(i, kc, vc)?);
        }
        let sc = arena.scratch(max_nb - 1)?;
        let tap_buf = arena.words(4 * max_b * H)?;
        let vram_bytes = w.bytes + arena.bytes;
        let sel_pin = OwnedPinned::new(sel_words(max_nb - 1) * 4)?;

        let null_st: sys::cudaStream_t = std::ptr::null_mut();
        sys::memset_async(sc.ctr.as_ptr().cast(), 0, sc.ctr.len(), null_st)?;
        sys::stream_sync(null_st)?;

        let st_mmap = st.mmap;
        // Selector lookups are random 512-byte rows; readahead only wastes RAM.
        #[cfg(target_os = "linux")]
        let _ = st_mmap.advise(memmap2::Advice::Random);

        Ok(Self {
            layers,
            fc,
            hidden_norm,
            final_norm,
            hidden_proj,
            st_mmap,
            pred_off,
            succ_off,
            sc,
            mask_rows: OnceLock::new(),
            sel_pin,
            cap,
            max_nb,
            tap_buf,
            max_b,
            ctx_pos: 0,
            vram_bytes,
            _allocs: mem,
        })
    }
}
