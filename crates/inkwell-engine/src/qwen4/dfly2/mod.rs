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
use inkwell_cuda::qwen4 as k;
use inkwell_cuda::{sys, GpuContext};
use inkwell_sampler::SampleDist;
use inkwell_cuda::stream::CudaStream;

use super::{bf16_to_f32, glue, ple, profile, step, weights::Weights, Plan, Scratch};
use super::mtp::Sampling;
use safetensors::StFile;

mod safetensors;

pub const H: usize = 2048;
pub const FF: usize = 6144;
pub const NH: usize = 16;
pub const NKV: usize = 2;
pub const DH: usize = 256;
pub const N_LAYERS: usize = 5;
pub const SLOTS: usize = 8;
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

fn penalty_history(s: &Sampling<'_>) -> Option<Vec<u32>> {
    let p = s.penalties;
    let repeat_on = p.repeat > 0.0 && (p.repeat - 1.0).abs() > f32::EPSILON;
    (p.last_n != 0 && (repeat_on || p.frequency != 0.0 || p.presence != 0.0))
        .then(|| s.recent[s.recent.len().saturating_sub(p.last_n)..].to_vec())
}

fn sample_row(s: &mut Sampling<'_>, logits: &mut Vec<f32>, history: Option<&[u32]>) -> SampleDist {
    if let Some(recent) = history {
        inkwell_sampler::apply_penalties(logits, recent, s.penalties);
    }
    s.sampler.distribution(logits, s.scratch)
}

fn can_gpu_topk(sampler: &inkwell_sampler::Sampler, vocab: usize) -> bool {
    cfg!(not(feature = "host-glue"))
        && sampler.top_k >= 1
        && sampler.top_k <= 64
        && sampler.top_k < vocab
        && sampler.temperature.is_finite()
        && sampler.temperature > 0.0
}

fn row_embed_f32(w: &Weights, tok: u32, out: &mut [f32; H]) -> Result<()> {
    let row_b = H * 2;
    let data = w.dir.data(&w.global.embed)?;
    let at = tok as usize * row_b;
    let row = data
        .get(at..at + row_b)
        .ok_or_else(|| Error::Format(format!("token {tok} past embedding table")))?;
    for (dst, c) in out.iter_mut().zip(row.as_chunks::<2>().0) {
        *dst = bf16_to_f32(u16::from_le_bytes(*c));
    }
    Ok(())
}

fn upload_embed(
    ring: &mut PinnedRing, dst: &DeviceSlice, vals: &[f32; H], stream: &CudaStream,
) -> Result<()> {
    let mut block = ring.alloc(H * 4)?;
    let host = block.as_mut_slice();
    for (i, v) in vals.iter().enumerate() {
        host[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    sys::memcpy_async(
        dst.as_ptr().cast(), block.ptr().cast(), H * 4,
        sys::MEMCPY_H2D, stream.raw(),
    )?;
    Ok(())
}

#[expect(clippy::too_many_arguments, reason = "one line of the group's disjoint engine scratch")]
pub(super) fn draft_forward(
    d: &mut Dfly2,
    w: &Weights,
    scratch: &Scratch,
    plan: &Plan,
    ring: &mut PinnedRing,
    stream: &CudaStream,
    committed: &[u32],
    t0: u32,
    pos: usize,
    kd: usize,
    min_draft_prob: f64,
    mut sampling: Option<&mut Sampling<'_>>,
    proposals: &mut Vec<SampleDist>,
    drafts: &mut Vec<u32>,
) -> Result<()> {
    profile::mark("draft_gap", stream)?;
    ple::prefetch_token(w, plan, committed, &[], t0);
    let mut ple_prefix = Vec::with_capacity(kd + 1);
    ple_prefix.push(t0);
    let s = &mut d.sc;
    let mut anchor = [0.0f32; H];
    row_embed_f32(w, t0, &mut anchor)?;
    upload_embed(ring, &s.anchor_emb, &anchor, stream)?;
    // en / hn / eh_proj / slot0.
    k::dfly2_rmsnorm_f16g(&s.anchor_emb, &d.enorm, &s.eh_en, 1, H, EPS, stream)?;
    k::dfly2_rmsnorm_f16g(&d.tap_hidden, &d.hnorm, &s.eh_hn, 1, H, EPS, stream)?;
    k::dfly2_cat2(&s.eh_in, &s.eh_en, &s.eh_hn, H, stream)?;
    dk::dflash_quant_x_g128(&s.eh_in, &s.xq, &s.xs, 1, 2 * H, stream)?;
    dk::dflash_q4_g128_gemm(&[(d.eh_proj.view(), &s.eh_fused)], &s.xq, &s.xs, 1, stream)?;
    k::dfly2_mtp_slot0(
        &s.anchor_emb, &s.eh_fused, &d.mtp_gate, &d.mask_emb, &s.x, H, SLOTS, stream,
    )?;
    profile::mark("dfly_eh", stream)?;
    let eps = EPS;
    for (li, layer) in d.layers.iter().enumerate() {
        let tap = &d.tap_kv[li];
        let n_ctx = d.tap_n_ids;
        k::dfly2_rmsnorm_f16g(&s.x, &layer.in_ln, &s.xn, SLOTS, H, eps, stream)?;
        dk::dflash_quant_x_g128(&s.xn, &s.xq, &s.xs, SLOTS, H, stream)?;
        dk::dflash_q4_g128_gemm(
            &[
                (layer.q.view(), &s.qraw),
                (layer.k.view(), &s.kraw),
                (layer.v.view(), &s.v),
            ],
            &s.xq, &s.xs, SLOTS, stream,
        )?;
        k::dfly2_split_qgate(&s.qraw, &s.q, &s.gate, SLOTS, NH, DH, stream)?;
        k::dfly2_norm_rope(
            &s.q, &layer.q_norm, &plan.freq, &s.qrot, SLOTS, NH, DH, 64, pos, eps, stream,
        )?;
        k::dfly2_norm_rope(
            &s.kraw, &layer.k_norm, &plan.freq, &s.krot, SLOTS, NKV, DH, 64, pos, eps, stream,
        )?;
        k::dfly2_sigmoid(&s.gate, SLOTS * NH * DH, stream)?;
        let local_dst = tap.range(n_ctx * CELL_BYTES, SLOTS * CELL_BYTES);
        glue::kv_pack_f16(
            &local_dst, &s.krot, &s.v, NKV, DH, SLOTS, NKV * DH, NKV * DH, ring, stream,
        )?;
        let total = n_ctx + SLOTS;
        k::dfly2_attn_batch(tap, &s.qrot, total, &plan.attn_scr, stream)?;
        k::dfly2_attn_combine(&plan.attn_scr, &s.gate, &s.attn, stream)?;
        dk::dflash_quant_x_g128(&s.attn, &s.xq, &s.xs, SLOTS, NH * DH, stream)?;
        dk::dflash_q4_g128_gemm(&[(layer.o.view(), &s.o)], &s.xq, &s.xs, SLOTS, stream)?;
        k::dfly2_add_inplace(&s.x, &s.o, SLOTS * H, stream)?;
        k::dfly2_rmsnorm_f16g(&s.x, &layer.post_ln, &s.xn, SLOTS, H, eps, stream)?;
        dk::dflash_quant_x_g128(&s.xn, &s.xq, &s.xs, SLOTS, H, stream)?;
        dk::dflash_q4_g128_gate_up(
            layer.gate.view(), layer.up.view(), &s.xq, &s.xs, &s.act, SLOTS, stream,
        )?;
        dk::dflash_quant_x_g128(&s.act, &s.xq, &s.xs, SLOTS, FF, stream)?;
        dk::dflash_q4_g128_gemm(&[(layer.down.view(), &s.mlp)], &s.xq, &s.xs, SLOTS, stream)?;
        k::dfly2_add_inplace(&s.x, &s.mlp, SLOTS * H, stream)?;
    }
    profile::mark("dfly_trunk", stream)?;
    k::dfly2_rmsnorm_f16g(&s.x, &d.norm_w, &s.z, SLOTS, H, eps, stream)?;
    k::dfly2_rmsnorm_f16g(&s.z, &d.hc.hidden_norm, &s.hnorm, SLOTS, H, eps, stream)?;
    dk::dflash_quant_x_g128(&s.hnorm, &s.xq, &s.xs, SLOTS, H, stream)?;
    dk::dflash_q4_g128_gemm(
        &[(d.hc.k_in.view(), &s.hck_raw), (d.hc.v_in.view(), &s.hcv)],
        &s.xq, &s.xs, SLOTS, stream,
    )?;
    k::dfly2_norm_rope(
        &s.hck_raw, &d.hc.k_norm, &plan.freq, &s.hck_rot, SLOTS, NKV, DH, 64, pos, eps, stream,
    )?;
    glue::kv_pack_f16(
        &s.hc_local_kv, &s.hck_rot, &s.hcv, NKV, DH, SLOTS, NKV * DH, NKV * DH,
        ring, stream,
    )?;
    let dv = plan.draft_head.as_ref().map_or_else(
        || crate::qwen4::mtp::draft_vocab_rows(w.config.vocab as usize),
        |h| h.n,
    );
    profile::mark("dfly_hcprep", stream)?;
    let logits_row = scratch.row("logits", 0);
    let logits_dv = logits_row.range(0, dv * 4);
    let xh = scratch.row("xh", 0);
    let t_head = scratch.row("t_head", 0);
    let mut prev = t0;
    for slot_r in 1..=kd {
        let mut emb = [0.0f32; H];
        row_embed_f32(w, prev, &mut emb)?;
        upload_embed(ring, &s.pe, &emb, stream)?;
        k::dfly2_rmsnorm_f16g(&s.pe, &d.hc.embed_norm, &s.en, 1, H, eps, stream)?;
        k::dfly2_cat2(
            &s.hc_cat,
            &s.hnorm.range(slot_r * H * 4, H * 4),
            &s.en, H, stream,
        )?;
        dk::dflash_quant_x_g128(&s.hc_cat, &s.xq, &s.xs, 1, 2 * H, stream)?;
        dk::dflash_q4_g128_gemm(
            &[(d.hc.q_in.view(), &s.hc_qraw)], &s.xq, &s.xs, 1, stream,
        )?;
        dk::dflash_q4_g128_gate_up(
            d.hc.gate_proj.view(), d.hc.up_proj.view(), &s.xq, &s.xs,
            &s.hc_act, 1, stream,
        )?;
        k::dfly2_norm_rope(
            &s.hc_qraw, &d.hc.q_norm, &plan.freq, &s.hc_qrot, 1, NH, DH, 64,
            pos + slot_r, eps, stream,
        )?;
        dk::dflash_quant_x_g128(&s.hc_act, &s.xq, &s.xs, 1, H, stream)?;
        dk::dflash_q4_g128_gemm(
            &[(d.hc.down_proj.view(), &s.hc_down)], &s.xq, &s.xs, 1, stream,
        )?;
        let n_ctx = d.tap_n_ids;
        let tap = &d.tap_kv[N_LAYERS - 1];
        let local_words = (slot_r + 1) * CELL_BYTES / 4;
        k::conv_copy(
            &tap.range(n_ctx * CELL_BYTES, (slot_r + 1) * CELL_BYTES),
            &s.hc_local_kv,
            local_words, stream,
        )?;
        let total = n_ctx + slot_r + 1;
        let ids = d.ids.range(0, total * 4);
        k::attn_fp16(
            tap, &plan.bt, 1, &ids, total, total,
            &s.hc_qrot, &d.ones, &s.hc_attn, NH, NKV, DH, 0.0625, &plan.attn_scr, stream,
        )?;
        dk::dflash_quant_x_g128(&s.hc_attn, &s.xq, &s.xs, 1, NH * DH, stream)?;
        dk::dflash_q4_g128_gemm(
            &[(d.hc.o_proj.view(), &s.hc_o)], &s.xq, &s.xs, 1, stream,
        )?;
        k::dfly2_add3(
            &s.hc_h,
            &s.z.range(slot_r * H * 4, H * 4),
            &s.hc_down, &s.hc_o, H, stream,
        )?;
        k::dfly2_conf_sigmoid(&s.hc_h, &d.conf_w, &d.conf_b, H, &s.conf_prob, stream)?;
        match &plan.draft_head {
            Some(h) => step::exl3_proj(h, &s.hc_h, &xh, &t_head, &logits_dv, 1, None, stream)?,
            None => step::exl3_proj(&w.global.lm_head, &s.hc_h, &xh, &t_head, &logits_dv, 1, None, stream)?,
        }
        if let Some(sp) = sampling.as_deref_mut() {
            let mut recent = penalty_history(sp);
            let use_topk = recent.is_none() && can_gpu_topk(sp.sampler, dv);
            let logits_bytes = dv * 4;
            let (per_row, id_bytes) = if use_topk {
                let per_row = glue::topk_blocks(dv) * sp.sampler.top_k;
                let id_bytes = per_row * 4;
                glue::topk_rows(
                    &logits_dv,
                    &t_head.range(0, id_bytes),
                    &t_head.range(id_bytes, id_bytes),
                    dv, 1, sp.sampler.top_k, stream,
                )?;
                (per_row, id_bytes)
            } else {
                (0, 0)
            };
            let topk_bytes = 2 * id_bytes;
            let read_bytes = if use_topk { 4 + topk_bytes } else { 4 + logits_bytes };
            let block = ring.alloc(read_bytes)?;
            // SAFETY: `block` covers the copies; the stream sync bounds them.
            unsafe {
                sys::memcpy_async(
                    block.ptr().cast(), s.conf_prob.as_const_ptr().cast(), 4,
                    sys::MEMCPY_D2H, stream.raw(),
                )?;
                if use_topk {
                    sys::memcpy_async(
                        block.ptr().add(4).cast(), t_head.as_const_ptr().cast(), topk_bytes,
                        sys::MEMCPY_D2H, stream.raw(),
                    )?;
                } else {
                    sys::memcpy_async(
                        block.ptr().add(4).cast(), logits_row.as_const_ptr().cast(),
                        logits_bytes, sys::MEMCPY_D2H, stream.raw(),
                    )?;
                }
            }
            stream.synchronize()?;
            let raw = &block.as_slice()[..read_bytes];
            let conf = f32::from_le_bytes(raw[..4].try_into().expect("4-byte conf"));
            let q = if d.conf_clip > 0.0 && conf < d.conf_clip {
                ring.reset();
                break;
            } else if use_topk {
                let ids: Vec<u32> = raw[4..4 + id_bytes]
                    .as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
                let vals: Vec<f32> = raw[4 + id_bytes..4 + topk_bytes]
                    .as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
                debug_assert_eq!(ids.len(), per_row);
                sp.sampler.distribution_from_candidates(&ids, &vals, sp.scratch)
            } else {
                d.logit_buf.clear();
                d.logit_buf.extend(
                    raw[4..4 + logits_bytes].as_chunks::<4>().0.iter()
                        .map(|c| f32::from_le_bytes(*c)),
                );
                sample_row(sp, &mut d.logit_buf, recent.as_deref())
            };
            let tok = q.sample(sp.rng);
            ring.reset();
            proposals.push(q);
            drafts.push(tok);
            ple::prefetch_token(w, plan, committed, &ple_prefix, tok);
            ple_prefix.push(tok);
            prev = tok;
            if let Some(r) = &mut recent {
                r.push(tok);
            }
            if min_draft_prob > 0.0 && proposals.last().is_some_and(|p| p.prob(tok) < min_draft_prob) {
                break;
            }
        } else {
            glue::argmax_rows(
                &logits_dv, &s.argmax, &s.argmax_val, dv, 1, ring, stream,
            )?;
            let block = ring.alloc(8)?;
            // SAFETY: 4-byte D2H into each half of the pinned 8-byte block.
            unsafe {
                sys::memcpy_async(
                    block.ptr().cast(), s.conf_prob.as_const_ptr().cast(), 4,
                    sys::MEMCPY_D2H, stream.raw(),
                )?;
                sys::memcpy_async(
                    block.ptr().add(4).cast(), s.argmax.as_const_ptr().cast(), 4,
                    sys::MEMCPY_D2H, stream.raw(),
                )?;
            }
            stream.synchronize()?;
            let raw = &block.as_slice()[..8];
            let conf = f32::from_le_bytes(raw[..4].try_into().expect("4-byte conf"));
            let tok = u32::from_le_bytes(raw[4..8].try_into().expect("4-byte id"));
            ring.reset();
            if d.conf_clip > 0.0 && conf < d.conf_clip {
                break;
            }
            drafts.push(tok);
            prev = tok;
        }
    }
    profile::mark("dfly2_draft", stream)?;
    stream.synchronize()?;
    ring.reset();
    Ok(())
}

/// Copy the committed target row's hidden state and selected QSA KV into the
/// drafter tap. Leaves `tap_ready = false` when the target KV mapping is not
/// the identity prefix (wave mode / eviction) or a sparse selection is absent.
pub(super) fn capture_tap(
    d: &mut Dfly2,
    plan: &Plan,
    scratch: &Scratch,
    stream: &CudaStream,
    target_pos: usize,
    hidden_row: usize,
    sel_slot: usize,
) -> Result<()> {
    let end = target_pos + 1;
    let hidden = scratch.row("hidden", hidden_row);
    sys::memcpy_async(
        d.tap_hidden.as_ptr().cast(), hidden.as_const_ptr().cast(),
        H * 4, sys::MEMCPY_D2D, stream.raw(),
    )?;
    let dense = end <= QSA_DENSE;
    if !dense && (plan.dfly_sel_mask.get() & 0x1f) != 0x1f {
        d.tap_ready = false;
        return Ok(());
    }
    let n_ids = if dense { end } else { 2048 + end % 4 };
    if n_ids == 0 || n_ids > TAP_CAP || end > plan.ctx_cap {
        d.tap_ready = false;
        return Ok(());
    }
    for (q_idx, &il) in QSA_LAYERS.iter().enumerate() {
        let Some(at) = plan.attn[il].as_ref() else {
            d.tap_ready = false;
            return Ok(());
        };
        let (ids, src_cells) = if dense {
            (plan.ids_identity.range(0, n_ids * 4), end)
        } else {
            (plan.dfly_sel[q_idx].range(sel_slot * 2056 * 4, n_ids * 4), end)
        };
        if at.kv_ram.is_some() {
            if !at.kv_ram.as_ref().is_some_and(|ram| ram.identity_through(end)) {
                d.tap_ready = false;
                return Ok(());
            }
            inkwell_cuda::qwen4::dfly2_capture_nvfp4(
                &at.kv, &ids, &d.tap_kv[q_idx], n_ids, src_cells, stream,
            )?;
        } else {
            inkwell_cuda::qwen4::dfly2_capture_fp16(
                &at.kv, &ids, &d.tap_kv[q_idx], n_ids, src_cells, stream,
            )?;
        }
    }
    d.tap_n_ids = n_ids;
    d.tap_pos = target_pos;
    d.tap_ready = true;
    Ok(())
}

impl Dfly2 {
    /// Device bytes this drafter holds (weights + tap + scratch).
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.weight_bytes
    }
}
