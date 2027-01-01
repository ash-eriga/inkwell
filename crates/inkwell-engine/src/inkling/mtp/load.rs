//! DSpark MTP struct layout and loader (`mtp.safetensors`).

use std::path::Path;

use inkwell_core::{Error, Result};
use inkwell_cuda::{sys, CudaEvent, CudaStream, DeviceSlice};
use memmap2::Mmap;

use super::super::scratch::{OwnedAllocs, OwnedPinned};
use super::super::weights::{f32_bytes, Exl3W, Up};
use super::safetensors::StFile;
use super::{FF, H, HD, LOGITS_PAD, NKV, N_LAYERS, NH, RANK, RNN_IN, WINDOW};

pub(super) struct MtpLayer {
    pub(super) q: Exl3W,
    pub(super) k: Exl3W,
    pub(super) v: Exl3W,
    pub(super) o: Exl3W,
    pub(super) kctx: Exl3W,
    pub(super) vctx: Exl3W,
    pub(super) gate: Exl3W,
    pub(super) up: Exl3W,
    pub(super) down: Exl3W,
    pub(super) in_ln: DeviceSlice,
    pub(super) post_ln: DeviceSlice,
    pub(super) q_norm: DeviceSlice,
    pub(super) k_norm: DeviceSlice,
    pub(super) k_norm_ctx: DeviceSlice,
    pub(super) dflare_norm: Option<DeviceSlice>,
    pub(super) alpha4: DeviceSlice,
    pub(super) kc: DeviceSlice, // FP16 [cap][NKV][HD]
    pub(super) vc: DeviceSlice, // FP16 [cap][NKV][HD]
    pub(super) cap: usize,
}

/// DSpark 3-layer EXL3 + Markov GRU speculative drafter.
pub(in crate::inkling) struct MtpDrafter {
    pub(super) layers: [MtpLayer; N_LAYERS],
    pub(super) final_norm: DeviceSlice,
    pub(super) dflare_norm_f: Option<DeviceSlice>,
    pub(super) alpha4_f: DeviceSlice,
    pub(super) mask_embed: Vec<f32>,
    pub(super) rnn_proj: Exl3W,
    pub(super) rnn_bias: DeviceSlice,
    pub(super) hidden_out: Exl3W,
    pub(super) ho_bias: DeviceSlice,
    // `markov_w1` BF16 [201024, 256] kept strictly in HOST mmap (saves 98.16 MiB VRAM!).
    pub(super) st_mmap: Mmap,
    pub(super) markov_w1_off: usize,
    pub(super) markov_w1_rows: usize,
    // Shared scratch (ONE EXL3 slab across all 29 weights + body/markov buffers).
    pub(super) xh: DeviceSlice,
    pub(super) t_part: DeviceSlice,
    pub(super) ctr: DeviceSlice,
    pub(super) x_buf: DeviceSlice,
    pub(super) res_buf: DeviceSlice,
    pub(super) h_buf: DeviceSlice,
    pub(super) q_buf: DeviceSlice,
    pub(super) k_buf: DeviceSlice,
    pub(super) v_buf: DeviceSlice,
    pub(super) att_buf: DeviceSlice,
    pub(super) o_buf: DeviceSlice,
    pub(super) g_buf: DeviceSlice,
    pub(super) u_buf: DeviceSlice,
    pub(super) act_buf: DeviceSlice,
    pub(super) hid_buf: DeviceSlice,
    pub(super) f_buf: DeviceSlice,
    pub(super) ctx_u: DeviceSlice,
    pub(super) ctx_k: DeviceSlice,
    pub(super) ctx_v: DeviceSlice,
    pub(super) m_state: DeviceSlice,
    pub(super) m_w1: DeviceSlice,
    pub(super) m_rnn_in: DeviceSlice,
    pub(super) m_raw: DeviceSlice,
    pub(super) m_lat: DeviceSlice,
    pub(super) m_ho: DeviceSlice,
    pub(super) m_u2: DeviceSlice,
    pub(super) m_logits: DeviceSlice,
    pub(super) m_part_val: DeviceSlice,
    pub(super) m_part_idx: DeviceSlice,
    pub(super) m_part_sum: DeviceSlice,
    pub(super) m_arg_id: DeviceSlice,
    pub(super) m_arg_prob: DeviceSlice,
    pub(super) arg_pin: OwnedPinned,
    pub(super) arg_ev: CudaEvent,
    // Target feature tap slabs (`[4][max_b][H]` for verify, `[4][1][H]` for latest row).
    pub(in crate::inkling) tap_buf: DeviceSlice,
    pub(in crate::inkling) tap_last: DeviceSlice,
    pub(in crate::inkling) max_b: usize,
    pub(in crate::inkling) max_nb: usize,
    pub(in crate::inkling) ctx_pos: usize,
    pub(in crate::inkling) vram_bytes: usize,
    _allocs: OwnedAllocs,
}

fn softmax4(v: &[f32]) -> [f32; 4] {
    let mx = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut e = [0f32; 4];
    let mut s = 0f32;
    for i in 0..4 {
        e[i] = (v[i] - mx).exp();
        s += e[i];
    }
    for x in &mut e {
        *x /= s;
    }
    e
}

/// Drop clean page-cache pages for `path` right after uploading MTP GPU tensors,
/// matching `weights::drop_shard_cache` so desktop host RAM stays lean.
fn drop_file_cache(path: &Path) {
    const POSIX_FADV_DONTNEED: i32 = 4;
    unsafe extern "C" {
        fn posix_fadvise(fd: i32, off: i64, len: i64, advice: i32) -> i32;
    }
    use std::os::unix::io::AsRawFd;
    if let Ok(f) = std::fs::File::open(path) {
        // SAFETY: valid open file descriptor with whole-file hint.
        unsafe { posix_fadvise(f.as_raw_fd(), 0, 0, POSIX_FADV_DONTNEED) };
    }
}

impl MtpDrafter {
    /// Device bytes of the persistent context state (three layer rings plus
    /// `tap_last`), for the checkpoint snapshot and load-time estimation.
    pub(in crate::inkling) fn context_size_estimate(max_ctx: usize) -> usize {
        (0..N_LAYERS)
            .map(|l| {
                let cap = if l == 1 { max_ctx.min(2048).max(WINDOW) } else { WINDOW };
                2 * cap * NKV * HD * 2
            })
            .sum::<usize>()
            + 4 * H * 4
    }

    /// Conservative load-time VRAM estimate for [`Self::load`]: exact KV and
    /// scratch sizes plus the fixed DSpark EXL3 weight payload.
    pub(in crate::inkling) fn vram_estimate(max_ctx: usize, max_b: usize, max_nb: usize) -> usize {
        // 29 EXL3 projections in mtp.safetensors total 133,570,560 bytes.
        const WEIGHT_BOUND: usize = 136 << 20;
        let nb = max_nb.clamp(2, 8);
        let words = 4 * FF.max(RNN_IN)
            + 4 * 8 * FF.max(LOGITS_PAD / 8)
            + 4096
            + nb * (5 * H + 2 * NH * HD + 2 * NKV * HD + 3 * FF)
            + 11 * H + 8 * NKV * HD + 6 * RANK + RNN_IN + LOGITS_PAD + 194
            + 4 * max_b * H;
        WEIGHT_BOUND + Self::context_size_estimate(max_ctx) + words * 4
    }

    fn context_planes(&self) -> impl Iterator<Item = &DeviceSlice> {
        self.layers.iter().flat_map(|l| [&l.kc, &l.vc]).chain(std::iter::once(&self.tap_last))
    }

    /// Snapshot the persistent context state into host RAM.
    pub(in crate::inkling) fn save_context(&self, stream: &CudaStream, out: &mut Vec<u8>) -> Result<()> {
        out.resize(self.context_planes().map(DeviceSlice::len).sum(), 0);
        let mut off = 0usize;
        for plane in self.context_planes() {
            let len = plane.len();
            // SAFETY: `out` is sized to the sum of the plane lengths and the
            // stream sync below completes every transfer before returning.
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
            return Err(Error::Invalid("MTP context snapshot size mismatch".into()));
        }
        let mut off = 0usize;
        for plane in self.context_planes() {
            let len = plane.len();
            // SAFETY: `data` is checked to cover all planes and the stream
            // sync below completes every transfer before returning.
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

    /// Load `model_dir/mtp.safetensors` lazily onto `up`. Keeps `markov_w1`
    /// in host mmap and shares one EXL3 scratch buffer across all 29 weights.
    ///
    /// # Errors
    /// Missing `mtp.safetensors`, unexpected tensor layout, or CUDA OOM.
    #[expect(clippy::too_many_lines, reason = "linear loader matching exact mtp.safetensors contract")]
    pub(in crate::inkling) fn load(
        dir: &Path,
        max_ctx: usize,
        max_b: usize,
        max_nb: usize,
        up: &mut Up,
    ) -> Result<Self> {
        let path = dir.join("mtp.safetensors");
        if !path.exists() {
            return Err(Error::Format(format!("missing MTP checkpoint {}", path.display())));
        }
        let st = StFile::open(&path)?;
        let mut mem = OwnedAllocs::new();

        // Fuse weights: `[4][4]` -> softmax per row over the 4 target taps.
        let fuse_raw = st.read_f32_any(&[
            "fuse_weight",
            "dflare.fuse_weight",
            "feature_fuse.weight",
            "target_fuse_weight",
        ])?;
        if fuse_raw.len() != 16 {
            return Err(Error::Format(format!("mtp fuse_weight len {} != 16", fuse_raw.len())));
        }
        let mut alphas = Vec::with_capacity(4);
        for r in 0..4 {
            let a = softmax4(&fuse_raw[r * 4..r * 4 + 4]);
            alphas.push(up.upload(&f32_bytes(&a))?);
        }

        let shared_dflare = st
            .read_f32_any(&["dflare_norm.weight", "dflare.norm.weight", "input_norm.weight"])
            .ok();
        let mask_embed = st.read_f32_any(&["mask_embed", "mask_embed.weight", "mask_embedding.weight"])?;
        if mask_embed.len() != H {
            return Err(Error::Format(format!("mtp mask_embed len {} != {H}", mask_embed.len())));
        }
        let final_norm = up.upload(&f32_bytes(&st.read_f32("norm.weight")?))?;
        let dflare_norm_f = match &shared_dflare {
            Some(v) => Some(up.upload(&f32_bytes(v))?),
            None => None,
        };

        let mut layers_v = Vec::with_capacity(N_LAYERS);
        let mut kv_bytes = 0usize;
        for l in 0..N_LAYERS {
            let lp = format!("layers.{l}");
            let ap = format!("{lp}.self_attn");
            let mp = format!("{lp}.mlp");
            let q = st.load_exl3(&format!("{ap}.q_proj"), up)?;
            let k = st.load_exl3(&format!("{ap}.k_proj"), up)?;
            let v = st.load_exl3(&format!("{ap}.v_proj"), up)?;
            let o = st.load_exl3(&format!("{ap}.o_proj"), up)?;
            let kctx = st.load_exl3(&format!("{ap}.k_proj_ctx"), up)?;
            let vctx = st.load_exl3(&format!("{ap}.v_proj_ctx"), up)?;
            let gate = st.load_exl3(&format!("{mp}.gate_proj"), up)?;
            let up_w = st.load_exl3(&format!("{mp}.up_proj"), up)?;
            let down = st.load_exl3(&format!("{mp}.down_proj"), up)?;
            let in_ln = up.upload(&f32_bytes(&st.read_f32(&format!("{lp}.input_layernorm.weight"))?))?;
            let post_ln = up.upload(&f32_bytes(&st.read_f32(&format!("{lp}.post_attention_layernorm.weight"))?))?;
            let q_norm = up.upload(&f32_bytes(&st.read_f32(&format!("{ap}.q_norm.weight"))?))?;
            let k_norm = up.upload(&f32_bytes(&st.read_f32(&format!("{ap}.k_norm.weight"))?))?;
            let k_norm_ctx_s = format!("{ap}.k_norm_ctx.weight");
            let k_ctx_norm_s = format!("{ap}.k_ctx_norm.weight");
            let k_norm_s = format!("{ap}.k_norm.weight");
            let k_norm_ctx = up.upload(&f32_bytes(&st.read_f32_any(&[&k_norm_ctx_s, &k_ctx_norm_s, &k_norm_s])?))?;
            let dn_name = format!("{lp}.dflare_norm.weight");
            let dflare_norm = if st.tensor(&dn_name).is_some() {
                Some(up.upload(&f32_bytes(&st.read_f32(&dn_name)?))?)
            } else {
                match &shared_dflare {
                    Some(vec) => Some(up.upload(&f32_bytes(vec))?),
                    None => None,
                }
            };
            let cap = if l == 1 { max_ctx.min(2048).max(WINDOW) } else { WINDOW };
            let kv_sz = cap * NKV * HD * 2;
            let kc = mem.alloc_bytes(kv_sz)?;
            let vc = mem.alloc_bytes(kv_sz)?;
            kv_bytes += kv_sz * 2;
            layers_v.push(MtpLayer {
                q, k, v, o, kctx, vctx, gate, up: up_w, down,
                in_ln, post_ln, q_norm, k_norm, k_norm_ctx, dflare_norm,
                alpha4: alphas[l], kc, vc, cap,
            });
        }
        let layers: [MtpLayer; N_LAYERS] = layers_v
            .try_into()
            .map_err(|_| Error::Format("mtp layer count mismatch".into()))?;
        let rnn_proj = st.load_exl3("markov_head.rnn_proj", up)?;
        let rnn_bias = up.upload(&f32_bytes(&st.read_f32("markov_head.rnn_proj.bias")?))?;
        let hidden_out = st.load_exl3("markov_head.hidden_out", up)?;
        let ho_bias = up.upload(&f32_bytes(&st.read_f32("markov_head.hidden_out.bias")?))?;

        let w1_t = st
            .tensor("markov_head.markov_w1.weight")
            .ok_or_else(|| Error::Format("mtp missing markov_head.markov_w1.weight".into()))?;
        if w1_t.dtype != "BF16" || w1_t.shape.len() != 2 || w1_t.shape[1] != RANK {
            return Err(Error::Format(format!(
                "mtp markov_w1 unexpected dtype={} shape={:?}",
                w1_t.dtype, w1_t.shape
            )));
        }
        let markov_w1_off = st.data_start + w1_t.start;
        let markov_w1_rows = w1_t.shape[0];
        let w1_end = markov_w1_off.saturating_add(markov_w1_rows.saturating_mul(RANK * 2));
        if w1_end > st.mmap.len() {
            return Err(Error::Format("mtp markov_w1 range leaves file".into()));
        }
        let st_mmap = st.mmap;

        // Shared EXL3 scratch sized for largest dense/unembed call (chunk <= 4 rows).
        let nb = max_nb.clamp(2, 8);
        let xh = mem.alloc_f32(4 * FF.max(RNN_IN))?;
        let t_part = mem.alloc_f32(4 * 8 * FF.max(LOGITS_PAD / 8))?;
        let ctr = mem.alloc_i32(4096)?;
        let null_st: sys::cudaStream_t = std::ptr::null_mut();
        sys::memset_async(ctr.as_ptr().cast(), 0, ctr.len(), null_st)?;

        let x_buf = mem.alloc_f32(nb * H)?;
        let res_buf = mem.alloc_f32(nb * H)?;
        let h_buf = mem.alloc_f32(nb * H)?;
        let q_buf = mem.alloc_f32(nb * NH * HD)?;
        let k_buf = mem.alloc_f32(nb * NKV * HD)?;
        let v_buf = mem.alloc_f32(nb * NKV * HD)?;
        let att_buf = mem.alloc_f32(nb * NH * HD)?;
        let o_buf = mem.alloc_f32(nb * H)?;
        let g_buf = mem.alloc_f32(nb * FF)?;
        let u_buf = mem.alloc_f32(nb * FF)?;
        let act_buf = mem.alloc_f32(nb * FF)?;
        let hid_buf = mem.alloc_f32(nb * H)?;
        let f_buf = mem.alloc_f32(H)?;
        let ctx_u = mem.alloc_f32(4 * H)?;
        let ctx_k = mem.alloc_f32(4 * NKV * HD)?;
        let ctx_v = mem.alloc_f32(4 * NKV * HD)?;
        let m_state = mem.alloc_f32(RANK)?;
        let m_w1 = mem.alloc_f32(RANK)?;
        let m_rnn_in = mem.alloc_f32(RNN_IN)?;
        let m_raw = mem.alloc_f32(3 * RANK)?;
        let m_lat = mem.alloc_f32(RANK)?;
        let m_ho = mem.alloc_f32(H)?;
        let m_u2 = mem.alloc_f32(H)?;
        let m_logits = mem.alloc_f32(LOGITS_PAD)?;
        let m_part_val = mem.alloc_f32(64)?;
        let m_part_idx = mem.alloc_i32(64)?;
        let m_part_sum = mem.alloc_f32(64)?;
        let m_arg_id = mem.alloc_i32(1)?;
        let m_arg_prob = mem.alloc_f32(1)?;
        let arg_pin = OwnedPinned::new(8)?;
        let arg_ev = CudaEvent::dependency()?;
        let tap_buf = mem.alloc_f32(4 * max_b * H)?;
        let tap_last = mem.alloc_f32(4 * H)?;
        sys::stream_sync(null_st)?;

        // Release clean page-cache pages for the already-uploaded EXL3 tensors.
        drop_file_cache(&path);
        // Disable kernel readahead for random 512-byte `markov_w1` row reads.
        #[cfg(target_os = "linux")]
        let _ = st_mmap.advise(memmap2::Advice::Random);

        let w_bytes: usize = layers
            .iter()
            .flat_map(|l| [&l.q, &l.k, &l.v, &l.o, &l.kctx, &l.vctx, &l.gate, &l.up, &l.down])
            .chain([&rnn_proj, &hidden_out])
            .map(|w| w.trel.len() + w.suh.len() + w.svh.len())
            .sum();
        let sc_bytes = xh.len() + t_part.len() + ctr.len() + x_buf.len() + res_buf.len()
            + h_buf.len() + q_buf.len() + k_buf.len() + v_buf.len() + att_buf.len()
            + o_buf.len() + g_buf.len() + u_buf.len() + act_buf.len() + hid_buf.len()
            + f_buf.len() + ctx_u.len() + ctx_k.len() + ctx_v.len() + m_state.len()
            + m_w1.len() + m_rnn_in.len() + m_raw.len() + m_lat.len() + m_ho.len()
            + m_u2.len() + m_logits.len() + m_part_val.len() + m_part_idx.len()
            + m_part_sum.len() + m_arg_id.len() + m_arg_prob.len()
            + tap_buf.len() + tap_last.len();
        let vram_bytes = w_bytes + kv_bytes + sc_bytes;

        Ok(Self {
            layers,
            final_norm,
            dflare_norm_f,
            alpha4_f: alphas[3],
            mask_embed,
            rnn_proj,
            rnn_bias,
            hidden_out,
            ho_bias,
            st_mmap,
            markov_w1_off,
            markov_w1_rows,
            xh,
            t_part,
            ctr,
            x_buf,
            res_buf,
            h_buf,
            q_buf,
            k_buf,
            v_buf,
            att_buf,
            o_buf,
            g_buf,
            u_buf,
            act_buf,
            hid_buf,
            f_buf,
            ctx_u,
            ctx_k,
            ctx_v,
            m_state,
            m_w1,
            m_rnn_in,
            m_raw,
            m_lat,
            m_ho,
            m_u2,
            m_logits,
            m_part_val,
            m_part_idx,
            m_part_sum,
            m_arg_id,
            m_arg_prob,
            arg_pin,
            arg_ev,
            tap_buf,
            tap_last,
            max_b,
            max_nb: nb,
            ctx_pos: 0,
            vram_bytes,
            _allocs: mem,
        })
    }
}
