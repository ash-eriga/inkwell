//! `DFlash` 2 device passes: context append, block denoise, and the batched
//! target unembed with its top-16 readback.

use inkwell_core::{Error, Result};
use inkwell_cuda::inkling::spec as sk;
use inkwell_cuda::{sys, CudaStream, DeviceSlice};

use super::super::helpers::rms_ng;
use super::super::mtp::exl3_rows;
use super::super::weights::{bf16_to_f32, erng, Exl3W, Up};
use super::load::{sel_words, DFlashDrafter, Q4W};
use super::{
    CONV_COEF, EPS, FF, G, H, HD, MASK_TOKEN_ID, NH, NKV, SEL_RANK, THETA, TOP_K, VOCAB, WINDOW,
};

/// The target's host-resident embedding table and embedding norm.
#[derive(Clone, Copy)]
pub(super) struct TargetEmbed<'a> {
    pub(super) table: &'a [u8],
    pub(super) off: usize,
    pub(super) norm: &'a [f32],
}

impl TargetEmbed<'_> {
    /// Normalized input embedding of `id`, as the target computes it.
    fn row(&self, id: u32) -> Result<Vec<f32>> {
        let start = self.off + id as usize * H * 2;
        let raw = self
            .table
            .get(start..start + H * 2)
            .ok_or_else(|| Error::Invalid(format!("dflash2 embed row {id} out of range")))?;
        let mut out = vec![0f32; H];
        rms_ng(&bf16_to_f32(raw), &mut out);
        for (v, w) in out.iter_mut().zip(self.norm) {
            *v *= w;
        }
        Ok(out)
    }
}

/// Host copy of one block's selector inputs, `k` rows each.
pub(super) struct Candidates {
    /// `[k][TOP_K]` token ids, by descending target-head logit.
    pub(super) ids: Vec<u32>,
    /// `[k][TOP_K]` pre-softcap logits.
    pub(super) vals: Vec<f32>,
    /// `[k][SEL_RANK]` projected hidden states.
    pub(super) hp: Vec<f32>,
}

impl DFlashDrafter {
    pub(in crate::inkling) fn reset(&mut self) {
        self.ctx_pos = 0;
    }

    /// Quantize `x` into the shared int8 activation scratch.
    fn quant(&self, x: &DeviceSlice, rows: usize, k: usize, stream: &CudaStream) -> Result<()> {
        let sc = &self.sc;
        sk::dflash_quant_x_g128(x, &sc.xq, &sc.xs, rows, k, stream)
    }

    /// Apply up to three `(weight, output)` projections to the activations
    /// last quantized into the shared scratch.
    fn q4<const N: usize>(
        &self,
        projs: [(&Q4W, &DeviceSlice); N],
        rows: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let projs = projs.map(|(w, y)| (w.view(), y));
        sk::dflash_q4_g128_gemm(&projs, &self.sc.xq, &self.sc.xs, rows, stream)
    }

    /// Queue the block input upload. The mask rows never change, so only the
    /// first draft writes them; later drafts replace just the anchor row.
    fn upload_block(
        &self,
        anchor: u32,
        target: &TargetEmbed<'_>,
        up: &mut Up,
        stream: &CudaStream,
    ) -> Result<()> {
        let mut rows = target.row(anchor)?;
        if self.mask_rows.get().is_none() {
            rows.extend(target.row(MASK_TOKEN_ID)?.repeat(sk::DFLASH_MAX_ROWS - 1));
        }
        let bytes = rows.len() * 4;
        let mut pin = up.ring.alloc(bytes)?;
        let words = pin.as_mut_slice()[..bytes].as_chunks_mut::<4>().0;
        for (out, v) in words.iter_mut().zip(&rows) {
            *out = v.to_le_bytes();
        }
        sys::memcpy_async(
            self.sc.x.as_ptr().cast(), pin.ptr().cast(), bytes, sys::MEMCPY_H2D, stream.raw(),
        )?;
        self.mask_rows.get_or_init(|| ());
        Ok(())
    }

    /// Append `n_rows` committed target feature rows (`[4][feat_stride]`, row
    /// stride `H`) to every layer's context ring.
    pub(in crate::inkling) fn ctx_append(
        &mut self,
        feats: &DeviceSlice,
        feat_stride: usize,
        n_rows: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let mut off = 0usize;
        while off < n_rows {
            let ch = (n_rows - off).min(sk::DFLASH_MAX_ROWS);
            let sub = erng(feats, off * H, feats.len() / 4 - off * H);
            self.ctx_append_chunk(&sub, feat_stride, ch, stream)?;
            self.ctx_pos += ch;
            off += ch;
        }
        Ok(())
    }

    fn ctx_append_chunk(
        &self,
        feats: &DeviceSlice,
        feat_stride: usize,
        ch: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let sc = &self.sc;
        let pos0 = self.ctx_pos;
        sk::dflash_pack_taps(feats, feat_stride, H, &sc.pack, ch, H, stream)?;
        self.quant(&sc.pack, ch, 4 * H, stream)?;
        self.q4([(&self.fc, &sc.o)], ch, stream)?;
        sk::mtp_add_rmsnorm(&sc.o, None, &self.hidden_norm, &sc.h, None, ch, H, EPS, stream)?;
        // Every layer projects the same features, so one quantization serves all.
        self.quant(&sc.h, ch, H, stream)?;
        for ly in &self.layers {
            self.q4([(&ly.k, &sc.k), (&ly.v, &sc.v)], ch, stream)?;
            sk::mtp_qk_norm_rope(&sc.k, &ly.k_norm, pos0, ch, NKV, HD, THETA, EPS, stream)?;
            sk::mtp_kv_append_f16(&sc.k, &ly.kc, pos0, ch, self.cap, NKV, HD, stream)?;
            sk::mtp_kv_append_f16(&sc.v, &ly.vc, pos0, ch, self.cap, NKV, HD, stream)?;
        }
        Ok(())
    }

    /// Denoise `[anchor, MASK, ..]` (`nb` rows) into `sc.hid`.
    fn run_body(
        &self,
        anchor: u32,
        nb: usize,
        target: &TargetEmbed<'_>,
        up: &mut Up,
        stream: &CudaStream,
    ) -> Result<()> {
        let sc = &self.sc;
        self.upload_block(anchor, target, up, stream)?;

        let c = self.ctx_pos;
        // Each residual add also emits the next sublayer's normalized input.
        sk::mtp_add_rmsnorm(
            &sc.x, None, &self.layers[0].in_ln, &sc.h, Some(&sc.res), nb, H, EPS, stream,
        )?;
        for (li, ly) in self.layers.iter().enumerate() {
            sk::dflash_f16_gemm(&ly.ac_proj, &sc.h, &sc.cf, nb, H, CONV_COEF, stream)?;
            sk::dflash_conv_quant_g128(
                &sc.h, &ly.ac_base, &sc.cf, &sc.xq, &sc.xs, nb, H, stream,
            )?;
            self.q4([(&ly.q, &sc.q), (&ly.k, &sc.k), (&ly.v, &sc.v)], nb, stream)?;
            sk::mtp_qk_norm_rope(&sc.q, &ly.q_norm, c, nb, NH, HD, THETA, EPS, stream)?;
            sk::mtp_qk_norm_rope(&sc.k, &ly.k_norm, c, nb, NKV, HD, THETA, EPS, stream)?;
            sk::dflash_gqa_attn_f16(
                &sc.q, &ly.kc, &ly.vc, &sc.k, &sc.v, &sc.att,
                c, self.cap, nb, NKV, G, HD, WINDOW, stream,
            )?;
            self.quant(&sc.att, nb, NH * HD, stream)?;
            self.q4([(&ly.o, &sc.o)], nb, stream)?;
            sk::dflash_dyn_conv(&sc.o, &ly.ac_base, &sc.cf, &sc.conv, nb, H, true, stream)?;
            sk::mtp_add_rmsnorm(
                &sc.conv, Some(&sc.res), &ly.post_ln, &sc.h, Some(&sc.res), nb, H, EPS, stream,
            )?;

            sk::dflash_f16_gemm(&ly.mc_proj, &sc.h, &sc.cf, nb, H, CONV_COEF, stream)?;
            sk::dflash_conv_quant_g128(
                &sc.h, &ly.mc_base, &sc.cf, &sc.xq, &sc.xs, nb, H, stream,
            )?;
            sk::dflash_q4_g128_gate_up(
                ly.gate.view(), ly.up.view(), &sc.xq, &sc.xs, &sc.act, nb, stream,
            )?;
            self.quant(&sc.act, nb, FF, stream)?;
            self.q4([(&ly.down, &sc.o)], nb, stream)?;
            sk::dflash_dyn_conv(&sc.o, &ly.mc_base, &sc.cf, &sc.conv, nb, H, true, stream)?;
            let (norm, out, res_out) = match self.layers.get(li + 1) {
                Some(next) => (&next.in_ln, &sc.h, Some(&sc.res)),
                None => (&self.final_norm, &sc.hid, None),
            };
            sk::mtp_add_rmsnorm(
                &sc.conv, Some(&sc.res), norm, out, res_out, nb, H, EPS, stream,
            )?;
        }
        Ok(())
    }

    /// Run the block pass for `k >= 1` proposals and read back each one's
    /// top-16 target-head candidates and selector projection.
    pub(super) fn candidates(
        &self,
        anchor: u32,
        k: usize,
        nb_override: usize,
        target: &TargetEmbed<'_>,
        unembed: &Exl3W,
        up: &mut Up,
        stream: &CudaStream,
    ) -> Result<Candidates> {
        let sc = &self.sc;
        let stride = unembed.n;
        if unembed.k != H || stride < VOCAB || k * stride * 4 > sc.logits.len() {
            return Err(Error::Invalid(format!(
                "dflash2: unembed {}x{stride} does not fit the {k}-row logit scratch",
                unembed.k
            )));
        }
        let nb = nb_override.clamp(k + 1, self.max_nb.min(sk::DFLASH_MAX_ROWS));
        self.run_body(anchor, nb, target, up, stream)?;

        // Row 0 is the anchor; proposals start at row 1.
        let hid = erng(&sc.hid, H, k * H);
        exl3_rows(unembed, &hid, &sc.logits, k, [&sc.xh, &sc.t_part, &sc.ctr], stream)?;
        let ids = erng(&sc.sel, 0, k * TOP_K);
        let vals = erng(&sc.sel, k * TOP_K, k * TOP_K);
        let hp = erng(&sc.sel, 2 * k * TOP_K, k * SEL_RANK);
        sk::dflash_topk16_rows(
            &sc.logits, k, VOCAB, stride, (&sc.part_ids, &sc.part_vals), &ids, &vals, stream,
        )?;
        sk::dflash_f16_gemm(&self.hidden_proj, &hid, &hp, k, H, SEL_RANK, stream)?;

        let bytes = sel_words(k) * 4;
        let pin = self.sel_pin.as_ptr();
        sys::memcpy_async(
            pin.cast(), sc.sel.as_const_ptr().cast(), bytes, sys::MEMCPY_D2H, stream.raw(),
        )?;
        stream.synchronize()?;
        up.ring.reset();
        // SAFETY: the copy completed above, and `sel_pin` holds
        // `sel_words(max_nb - 1) * 4 >= bytes` bytes because `k < max_nb`.
        let raw = unsafe { std::slice::from_raw_parts(pin, bytes) };
        let words = raw.as_chunks::<4>().0;
        let (id_words, rest) = words.split_at(k * TOP_K);
        let (val_words, hp_words) = rest.split_at(k * TOP_K);
        Ok(Candidates {
            ids: id_words.iter().map(|w| u32::from_le_bytes(*w)).collect(),
            vals: val_words.iter().map(|w| f32::from_le_bytes(*w)).collect(),
            hp: hp_words.iter().map(|w| f32::from_le_bytes(*w)).collect(),
        })
    }
}
