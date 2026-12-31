//! DFly2-QSA INT4-g128 draft model (Qwen4-35B-A3B) with zero draft KV.
//!
//! The model is a 5-layer block drafter over the target's QSA context:
//! `X[0] = emb(anchor) + gate * eh_proj([norm(emb); norm(hidden)])`,
//! `X[1..7] = emb(mask)`, 5 bidirectional full-attention layers over the
//! target's selected QSA cells plus the 8 local slots, then a sequential
//! hidden-state correction (slots 1..7) over the target's last QSA layer
//! context and the causal local prefix.

use std::path::Path;

use inkwell_core::{Error, Result};
use inkwell_cuda::arena::{DeviceSlice, PinnedRing, VramArena};
use inkwell_cuda::inkling::spec as dk;
use inkwell_cuda::{sys, GpuContext};
use inkwell_cuda::stream::CudaStream;

use super::{bf16_to_f32, weights::Weights};
use safetensors::StFile;

mod safetensors;
mod capture;
mod forward;

pub(super) use capture::{capture_tap, capture_wave, CompactTap, WaveCapture};
pub(super) use forward::draft_forward;

pub const H: usize = 2048;
pub const FF: usize = 6144;
pub const NH: usize = 16;
pub const NKV: usize = 2;
pub const DH: usize = 256;
pub const N_LAYERS: usize = 5;
pub const SLOTS: usize = 8;
/// Maximum speculative draft depth for DFly2's fixed-cost 8-slot trunk.
pub const MAX_DRAFTS: usize = 3;
/// Verify rows captured per DFly2 step (anchor + `MAX_DRAFTS` proposals).
pub const TAP_ROWS: usize = MAX_DRAFTS + 1;
pub const EPS: f32 = 1e-6;
pub const QSA_LAYERS: [usize; 5] = [23, 27, 31, 35, 39];
/// `QSA_TOP_POOLS * QSA_POOL + 3`: dense identity below, sparse above.
pub const QSA_DENSE: usize = 2048 + 3;
pub const TAP_CAP: usize = QSA_DENSE + SLOTS;
const CELL_BYTES: usize = 2048;
const GROUP: usize = 128;
const FLUSH_BYTES: usize = 160 * 1024 * 1024;

pub struct Q4W {
    pub qdata: DeviceSlice,
    pub scales: DeviceSlice,
    pub k: usize,
    pub n: usize,
}

impl Q4W {
    fn view(&self) -> dk::DflashQ4<'_> {
        dk::DflashQ4 { qdata: &self.qdata, scales: &self.scales, k: self.k, n: self.n }
    }
}

pub struct Layer {
    q: Q4W,
    k: Q4W,
    v: Q4W,
    o: Q4W,
    gate: Q4W,
    up: Q4W,
    down: Q4W,
    in_ln: DeviceSlice,
    post_ln: DeviceSlice,
    q_norm: DeviceSlice,
    k_norm: DeviceSlice,
}

pub struct HiddenCorrection {
    k_in: Q4W,
    v_in: Q4W,
    q_in: Q4W,
    o_proj: Q4W,
    gate_proj: Q4W,
    up_proj: Q4W,
    down_proj: Q4W,
    embed_norm: DeviceSlice,
    hidden_norm: DeviceSlice,
    q_norm: DeviceSlice,
    k_norm: DeviceSlice,
}

pub struct ScratchBufs {
    x: DeviceSlice,
    xn: DeviceSlice,
    qraw: DeviceSlice,
    q: DeviceSlice,
    qrot: DeviceSlice,
    gate: DeviceSlice,
    kraw: DeviceSlice,
    krot: DeviceSlice,
    v: DeviceSlice,
    attn: DeviceSlice,
    o: DeviceSlice,
    act: DeviceSlice,
    mlp: DeviceSlice,
    z: DeviceSlice,
    hnorm: DeviceSlice,
    eh_in: DeviceSlice,
    eh_en: DeviceSlice,
    eh_hn: DeviceSlice,
    eh_fused: DeviceSlice,
    hck_raw: DeviceSlice,
    hcv: DeviceSlice,
    hck_rot: DeviceSlice,
    hc_local_kv: DeviceSlice,
    hc_cat: DeviceSlice,
    hc_qraw: DeviceSlice,
    hc_qrot: DeviceSlice,
    hc_act: DeviceSlice,
    hc_down: DeviceSlice,
    hc_o: DeviceSlice,
    hc_attn: DeviceSlice,
    hc_h: DeviceSlice,
    pe: DeviceSlice,
    en: DeviceSlice,
    xq: DeviceSlice,
    xs: DeviceSlice,
    argmax: DeviceSlice,
    argmax_val: DeviceSlice,
    conf_prob: DeviceSlice,
    anchor_emb: DeviceSlice,
}

#[allow(clippy::struct_field_names, reason = "the drafter's projection names mirror the checkpoint")]
pub struct Dfly2 {
    layers: Vec<Layer>,
    hc: HiddenCorrection,
    eh_proj: Q4W,
    enorm: DeviceSlice,
    hnorm: DeviceSlice,
    mtp_gate: DeviceSlice,
    norm_w: DeviceSlice,
    mask_emb: DeviceSlice,
    conf_w: DeviceSlice,
    conf_b: DeviceSlice,
    ones: DeviceSlice,
    ids: DeviceSlice,
    // Execution scratch.
    sc: ScratchBufs,
    // Target tap: hidden row + 5 layers of compact fp16 KV cells.
    tap_hidden: DeviceSlice,
    tap_kv: Vec<DeviceSlice>,
    pub(crate) tap_n_ids: usize,
    pub(crate) tap_pos: usize,
    pub(crate) tap_ready: bool,
    pub(crate) conf_clip: f32,
    logit_buf: Vec<f32>,
    weight_bytes: usize,
}

struct Uploader<'a> {
    perm: &'a mut VramArena,
    ring: &'a mut PinnedRing,
    h2d: &'a CudaStream,
    pending: usize,
}

impl Uploader<'_> {
    fn alloc(&mut self, bytes: usize) -> Result<DeviceSlice> {
        self.perm.alloc(bytes)
    }

    fn upload(&mut self, src: &[u8]) -> Result<DeviceSlice> {
        const CHUNK: usize = 16 * 1024 * 1024;
        let dst = self.alloc(src.len())?;
        let mut at = 0;
        while at < src.len() {
            let n = (src.len() - at).min(CHUNK);
            let mut block = self.ring.alloc(n)?;
            block.as_mut_slice()[..n].copy_from_slice(&src[at..at + n]);
            // SAFETY: `dst` is a live device allocation of src.len(); the
            // pinned block outlives the copy until the next flush syncs.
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
                self.h2d.synchronize()?;
                self.ring.reset();
                self.pending = 0;
            }
        }
        Ok(dst)
    }

    fn finish(&mut self) -> Result<()> {
        self.h2d.synchronize()?;
        self.ring.reset();
        self.pending = 0;
        Ok(())
    }

    fn q4(&mut self, st: &StFile, base: &str, k: usize, n: usize) -> Result<Q4W> {
        if k % GROUP != 0 || k == 0 || n == 0 {
            return Err(Error::Format(format!("dfly2 {base}: bad shape k={k} n={n}")));
        }
        let qdata = self.upload(st.raw(
            &format!("{base}.qdata"), "U8", &[n, k / 2],
        )?)?;
        let scales = self.upload(st.raw(
            &format!("{base}.scales"), "F16", &[n, k / GROUP],
        )?)?;
        Ok(Q4W { qdata, scales, k, n })
    }

    fn f16_vec(&mut self, st: &StFile, name: &str, len: usize, folded: bool) -> Result<DeviceSlice> {
        let raw = st.raw(name, "F16", &[len])?;
        let mut vals = Vec::with_capacity(len);
        for c in raw.as_chunks::<2>().0 {
            let v = safetensors::f16_to_f32(u16::from_le_bytes(*c));
            vals.push(if folded { 1.0 + v } else { v });
        }
        let mut bytes = Vec::with_capacity(len * 4);
        for v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.upload(&bytes)
    }

    fn f16_1x(&mut self, st: &StFile, name: &str, len: usize) -> Result<DeviceSlice> {
        let raw = st.raw(name, "F16", &[1, len])?;
        let mut bytes = Vec::with_capacity(len * 4);
        for c in raw.as_chunks::<2>().0 {
            let v = safetensors::f16_to_f32(u16::from_le_bytes(*c));
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.upload(&bytes)
    }

    fn f32_row(&mut self, vals: &[f32]) -> Result<DeviceSlice> {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.upload(&bytes)
    }
}

fn norm_name(base: &str) -> String {
    format!("{base}.weight")
}

impl Dfly2 {
    /// Load `path` (`dfly2_qsa_q4.safetensors`) into `perm`.
    ///
    /// # Errors
    /// [`Error::Format`] on a missing/mismatched tensor; CUDA errors.
    #[expect(clippy::too_many_lines, reason = "linear loader over the drafter's exact tensor contract")]
    pub fn load(
        path: &Path,
        w: &Weights,
        perm: &mut VramArena,
        ring: &mut PinnedRing,
        gpu: &GpuContext,
    ) -> Result<Self> {
        let st = StFile::open(path)?;
        let used_before = perm.used();
        let mut up = Uploader { perm, ring, h2d: &gpu.streams.h2d, pending: 0 };
        let mut layers = Vec::with_capacity(N_LAYERS);
        for i in 0..N_LAYERS {
            let lp = format!("layers.{i}");
            let ap = format!("{lp}.self_attn");
            let mp = format!("{lp}.mlp");
            layers.push(Layer {
                q: up.q4(&st, &format!("{ap}.q_proj"), H, NH * 2 * DH)?,
                k: up.q4(&st, &format!("{ap}.k_proj"), H, NKV * DH)?,
                v: up.q4(&st, &format!("{ap}.v_proj"), H, NKV * DH)?,
                o: up.q4(&st, &format!("{ap}.o_proj"), NH * DH, H)?,
                gate: up.q4(&st, &format!("{mp}.gate_proj"), H, FF)?,
                up: up.q4(&st, &format!("{mp}.up_proj"), H, FF)?,
                down: up.q4(&st, &format!("{mp}.down_proj"), FF, H)?,
                in_ln: up.f16_vec(&st, &norm_name(&format!("{lp}.input_layernorm")), H, true)?,
                post_ln: up.f16_vec(&st, &norm_name(&format!("{lp}.post_attention_layernorm")), H, true)?,
                q_norm: up.f16_vec(&st, &norm_name(&format!("{ap}.q_norm")), DH, true)?,
                k_norm: up.f16_vec(&st, &norm_name(&format!("{ap}.k_norm")), DH, true)?,
            });
        }
        let hc = HiddenCorrection {
            k_in: up.q4(&st, "hidden_correction.attention.k_in", H, NKV * DH)?,
            v_in: up.q4(&st, "hidden_correction.attention.v_in", H, NKV * DH)?,
            q_in: up.q4(&st, "hidden_correction.attention.q_in", 2 * H, NH * DH)?,
            o_proj: up.q4(&st, "hidden_correction.attention.o_proj", NH * DH, H)?,
            gate_proj: up.q4(&st, "hidden_correction.gate_proj", 2 * H, H)?,
            up_proj: up.q4(&st, "hidden_correction.up_proj", 2 * H, H)?,
            down_proj: up.q4(&st, "hidden_correction.down_proj", H, H)?,
            embed_norm: up.f16_vec(&st, &norm_name("hidden_correction.embed_norm"), H, true)?,
            hidden_norm: up.f16_vec(&st, &norm_name("hidden_correction.hidden_norm"), H, true)?,
            q_norm: up.f16_vec(&st, "hidden_correction.attention.q_norm.weight", DH, true)?,
            k_norm: up.f16_vec(&st, "hidden_correction.attention.k_norm.weight", DH, true)?,
        };
        let eh_proj = up.q4(&st, "mtp_fusion.eh_proj", 2 * H, H)?;
        let enorm = up.f16_vec(&st, &norm_name("mtp_fusion.enorm"), H, true)?;
        let hnorm = up.f16_vec(&st, &norm_name("mtp_fusion.hnorm"), H, true)?;
        let mtp_gate = up.f16_vec(&st, "mtp_fusion.gate", H, false)?;
        let norm_w = up.f16_vec(&st, "norm.weight", H, true)?;
        let conf_w = up.f16_1x(&st, "confidence_head.proj.weight", H)?;
        let conf_b = up.f16_vec(&st, "confidence_head.proj.bias", 1, false)?;
        // The mask token's target embedding row.
        let row_b = H * 2;
        let mask_tok = 248_077usize;
        let data = w.dir.data(&w.global.embed)?;
        let at = mask_tok * row_b;
        let row = data.get(at..at + row_b)
            .ok_or_else(|| Error::Format("mask token past embedding table".into()))?;
        let mut mask_vals = Vec::with_capacity(H);
        for c in row.as_chunks::<2>().0 {
            mask_vals.push(bf16_to_f32(u16::from_le_bytes(*c)));
        }
        let mask_emb = up.f32_row(&mask_vals)?;

        // Scratch planes and target tap.
        let f = |up: &mut Uploader<'_>, elems: usize| up.alloc(elems * 4);
        let x = f(&mut up, SLOTS * H)?;
        let xn = f(&mut up, SLOTS * H)?;
        let qraw = f(&mut up, SLOTS * NH * 2 * DH)?;
        let q = f(&mut up, SLOTS * NH * DH)?;
        let qrot = f(&mut up, SLOTS * NH * DH)?;
        let gate = f(&mut up, SLOTS * NH * DH)?;
        let kraw = f(&mut up, SLOTS * NKV * DH)?;
        let krot = f(&mut up, SLOTS * NKV * DH)?;
        let v = f(&mut up, SLOTS * NKV * DH)?;
        let attn = f(&mut up, SLOTS * NH * DH)?;
        let o = f(&mut up, SLOTS * H)?;
        let act = f(&mut up, SLOTS * FF)?;
        let mlp = f(&mut up, SLOTS * H)?;
        let z = f(&mut up, SLOTS * H)?;
        let hnorm_buf = f(&mut up, SLOTS * H)?;
        let eh_in = f(&mut up, 2 * H)?;
        let eh_en = f(&mut up, H)?;
        let eh_hn = f(&mut up, H)?;
        let eh_fused = f(&mut up, H)?;
        let hck_raw = f(&mut up, SLOTS * NKV * DH)?;
        let hcv = f(&mut up, SLOTS * NKV * DH)?;
        let hck_rot = f(&mut up, SLOTS * NKV * DH)?;
        let hc_local_kv = up.alloc(SLOTS * CELL_BYTES)?;
        let hc_cat = f(&mut up, 2 * H)?;
        let hc_qraw = f(&mut up, NH * DH)?;
        let hc_qrot = f(&mut up, NH * DH)?;
        let hc_act = f(&mut up, H)?;
        let hc_down = f(&mut up, H)?;
        let hc_o = f(&mut up, H)?;
        let hc_attn = f(&mut up, NH * DH)?;
        let hc_h = f(&mut up, H)?;
        let pe = f(&mut up, H)?;
        let en = f(&mut up, H)?;
        let xq = up.alloc(SLOTS * FF)?;
        let xs = up.alloc(SLOTS * (FF / GROUP) * 4)?;
        let argmax = f(&mut up, 1)?;
        let argmax_val = f(&mut up, 1)?;
        let conf_prob = f(&mut up, 1)?;
        let anchor_emb = f(&mut up, H)?;
        let tap_hidden = f(&mut up, H)?;
        let ids = up.alloc(TAP_CAP * 4)?;
        let mut id_host = Vec::with_capacity(TAP_CAP * 4);
        for i in 0..TAP_CAP {
            id_host.extend_from_slice(&i32::try_from(i).unwrap_or(0).to_le_bytes());
        }
        let mut id_block = up.ring.alloc(TAP_CAP * 4)?;
        id_block.as_mut_slice()[..TAP_CAP * 4].copy_from_slice(&id_host);
        sys::memcpy_async(
            ids.as_ptr().cast(), id_block.ptr().cast(), TAP_CAP * 4,
            sys::MEMCPY_H2D, up.h2d.raw(),
        )?;
        let ones = up.f32_row(&vec![1.0f32; NH * DH])?;
        let mut tap_kv = Vec::with_capacity(N_LAYERS);
        for _ in 0..N_LAYERS {
            tap_kv.push(up.alloc(TAP_CAP * CELL_BYTES)?);
        }
        up.finish()?;
        let weight_bytes = up.perm.used().saturating_sub(used_before);
        let conf_clip = inkwell_core::runtime_config::startup_var("INKWELL_Q4_DFLY2_CONF_CLIP")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .unwrap_or(0.0)
            .clamp(0.0, 1.0);
        Ok(Self {
            layers,
            hc,
            eh_proj,
            enorm,
            hnorm,
            mtp_gate,
            norm_w,
            mask_emb,
            conf_w,
            conf_b,
            ones,
            ids,
            sc: ScratchBufs {
                x, xn, qraw, q, qrot, gate, kraw, krot, v, attn, o, act, mlp, z,
                hnorm: hnorm_buf, eh_in, eh_en, eh_hn, eh_fused, hck_raw, hcv, hck_rot,
                hc_local_kv, hc_cat, hc_qraw, hc_qrot, hc_act, hc_down, hc_o, hc_attn,
                hc_h, pe, en, xq, xs, argmax, argmax_val, conf_prob, anchor_emb,
            },
            tap_hidden,
            tap_kv,
            tap_n_ids: 0,
            tap_pos: 0,
            tap_ready: false,
            conf_clip,
            logit_buf: Vec::new(),
            weight_bytes,
        })
    }
}

impl Dfly2 {
    /// Device bytes this drafter holds (weights + tap + scratch).
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.weight_bytes
    }
}

#[cfg(test)]
mod tests;
