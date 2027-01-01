//! Speculative head logits, `LoopCD` boundary handling, and conv/pos rollback.

use inkwell_core::{Error, Result};
use inkwell_cuda::inkling::spec as sk;
use inkwell_cuda::{exl3, inkling as ink, kernels, DeviceSlice};

use super::super::helpers::f32s;
use super::super::weights::erng;
use super::super::{Head, InklingEngine};
use super::{SpecState, EMB, LOGITS_PAD, VOCAB};

impl InklingEngine {
    /// Bit-exact greedy verification of `tokens` (`anchor` + `k` drafts, len in
    /// `2..=4`). Returns the target model's `argmax` token for every row
    /// `0..tokens.len()`, advancing engine state as if all rows committed; call
    /// [`Self::rollback_spec`] if `emit < tokens.len()`.
    ///
    /// # Errors
    /// Context exhaustion, invalid batch size, or CUDA failures.
    pub fn verify_block_greedy(&mut self, tokens: &[u32]) -> Result<Vec<u32>> {
        let bsz = tokens.len();
        if bsz == 1 {
            return Ok(vec![self.step_greedy(tokens[0])?]);
        }
        if self.kv_fmt == ink::KvFormat::K8V4 {
            return self.verify_block_greedy_k8v4(tokens);
        }
        self.verify_block_inner(tokens, Head::Greedy)?;
        let sp = self.spec.as_ref().expect("spec initialized");
        let pin = Self::d2h(&mut self.down, &self.stream, &[(&sp.arg_id, bsz)])?;
        let out = pin.as_slice()[..bsz * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        self.up.ring.reset();
        self.down.reset();
        Ok(out)
    }

    /// Bit-exact full-logits verification of `tokens` (`anchor` + `k` drafts,
    /// len in `2..=4`) for lossless sampled verification via `inkwell-sampler`.
    /// Returns `bsz * 200_058` softcapped f32 logits in row-major order.
    ///
    /// # Errors
    /// Context exhaustion, invalid batch size, or CUDA failures.
    pub fn verify_block_logits(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let bsz = tokens.len();
        if bsz == 1 {
            return self.step_logits(tokens[0]);
        }
        if self.kv_fmt == ink::KvFormat::K8V4 {
            return self.verify_block_logits_k8v4(tokens);
        }
        self.with_verify_block_logits(tokens, <[f32]>::to_vec)
    }

    /// Run `verify_block_inner(tokens, Head::Yes)` and borrow all `bsz * VOCAB`
    /// softcapped logits directly from the pinned download ring in a single
    /// stream sync (zero 3.2 MiB host `Vec<f32>` copy).
    pub(super) fn with_verify_block_logits<T>(
        &mut self,
        tokens: &[u32],
        f: impl FnOnce(&[f32]) -> T,
    ) -> Result<T> {
        let bsz = tokens.len();
        self.verify_block_inner(tokens, Head::Yes)?;
        let sp = self.spec.as_ref().expect("spec initialized");
        let rows: Vec<DeviceSlice> = (0..bsz)
            .map(|b| erng(&sp.logits, b * LOGITS_PAD, VOCAB))
            .collect();
        let parts: Vec<(&DeviceSlice, usize)> = rows.iter().map(|r| (r, VOCAB)).collect();
        let pin = Self::d2h(&mut self.down, &self.stream, &parts)?;
        let raw = &pin.as_slice()[..bsz * VOCAB * 4];
        let val = {
            // SAFETY: pinned CUDA host allocations are >= 256-byte aligned and
            // every 4-byte pattern produced by the kernel is a valid f32.
            let (pre, aligned, suf) = unsafe { raw.align_to::<f32>() };
            if cfg!(target_endian = "little") && pre.is_empty() && suf.is_empty() {
                f(aligned)
            } else {
                let owned = f32s(raw);
                f(&owned)
            }
        };
        drop(pin);
        self.down.reset();
        self.up.ring.reset();
        Ok(val)
    }
    /// Roll back conv states and session position after a verify block of `bsz`
    /// tokens accepted `emit` tokens (`1 <= emit <= bsz`).
    ///
    /// # Errors
    /// Invalid `emit` or CUDA copy failure.
    pub fn rollback_spec(&mut self, emit: usize) -> Result<()> {
        let (bsz, pos0, swa_row0) = {
            let sp = self.spec.as_ref().ok_or_else(|| Error::Invalid("spec not enabled".into()))?;
            (sp.last_bsz, sp.last_pos0, sp.last_swa_row0)
        };
        if emit == 0 || emit > bsz {
            return Err(Error::Invalid(format!("rollback_spec: emit {emit} outside 1..={bsz}")));
        }
        if emit < bsz {
            let sp = self.spec.as_ref().expect("spec enabled");
            let snap_ix = emit - 1;
            for v in 0..self.visits.len() {
                let ca_src = erng(&sp.conv_a_snap[v], snap_ix * 3 * EMB, 3 * EMB);
                let cf_src = erng(&sp.conv_f_snap[v], snap_ix * 3 * EMB, 3 * EMB);
                let ck_src = erng(&sp.conv_kv_snap[v], snap_ix * 6 * 1024, 6 * 1024);
                self.d2d(&self.conv_a[v], &ca_src, 3 * EMB)?;
                self.d2d(&self.conv_f[v], &cf_src, 3 * EMB)?;
                self.d2d(&self.kv_conv[v], &ck_src, 6 * 1024)?;
            }
        }
        self.pos = pos0 + u32::try_from(emit).unwrap_or(0);
        debug_assert_eq!(self.swa_row(), swa_row0 + emit);
        Ok(())
    }

    pub(super) fn verify_loopcd_boundary(
        &self,
        sp: &SpecState,
        pass: u32,
        head: Head,
        bsz: usize,
        ref_rows: &mut usize,
    ) -> Result<()> {
        let (Some(s), Some(snap)) = (&self.loopcd, &sp.loopcd_snap) else { return Ok(()); };
        let (max_b, hidden) = (sp.max_b, s.cfg.mode == crate::loopcd::Mode::Hidden);
        if pass == s.cfg.reference + 1 {
            if hidden {
                self.d2d(&erng(snap, 0, bsz * EMB), &sp.cur, bsz * EMB)?;
            } else if head != Head::No {
                for (i, &slot) in self.block_slots.iter().enumerate() {
                    self.d2d(&erng(snap, i * max_b * EMB, bsz * EMB), &erng(&sp.bank, slot * max_b * EMB, bsz * EMB), bsz * EMB)?;
                }
                self.d2d(&erng(snap, self.block_slots.len() * max_b * EMB, bsz * EMB), &sp.cur, bsz * EMB)?;
                *ref_rows = self.block_slots.len() + 1;
            }
        }
        if hidden && pass == self.cfg.n_loop && pass != s.cfg.reference + 1 {
            sk::loopcd_b(&sp.cur, snap, None, None, EMB, EMB, s.cfg.omega, true, bsz, &self.stream)?;
        }
        Ok(())
    }

    pub(super) fn verify_head_logits(
        &self,
        sp: &SpecState,
        head: Head,
        bsz: usize,
        ref_rows: usize,
    ) -> Result<()> {
        if head == Head::No { return Ok(()); }
        let (max_b, ue) = (sp.max_b, &self.ws.unembed);
        let ((out_query_off, _), (out_norm_off, _)) = (self.ws.g_output_query(), self.ws.g_out_norm());
        let fin_rows: Vec<*const f32> = self.block_slots.iter()
            .map(|&s| unsafe { sp.bank.as_f32().add(s * max_b * EMB).cast_const() })
            .chain(std::iter::once(sp.cur.as_f32().cast_const())).collect();
        let mix_norm = |rows: &[*const f32], xh_out: &DeviceSlice, save_tap3: bool| -> Result<()> {
            sk::mix_ptrs_b(rows, &erng(&self.ws.glue_dev, out_query_off, EMB), &sp.cur_h, EMB, rows.len(), 1, bsz, 1.0 / (EMB as f32).sqrt(), &self.stream)?;
            kernels::rmsnorm_f32(&sp.cur_h, &erng(&self.ws.glue_dev, out_norm_off, EMB), &sp.cur_h, bsz, EMB, 1e-6, &self.stream)?;
            if save_tap3 {
                if let Some(mtp) = self.mtp.as_ref() {
                    self.d2d(&erng(&mtp.tap_buf(), 3 * mtp.max_b() * EMB, bsz * EMB), &sp.cur_h, bsz * EMB)?;
                }
            }
            exl3::had_in_b(&sp.cur_h, &ue.suh, xh_out, ue.k, bsz, &self.stream)
        };
        let mut dual_done = false;
        if self.loopcd.as_ref().is_some_and(|s| s.cfg.mode != crate::loopcd::Mode::Hidden) {
            if let (Some(snap), Some(ref_logits)) = (&sp.loopcd_snap, &sp.ref_logits) {
                let r_rows: Vec<*const f32> = (0..ref_rows).map(|i| unsafe { snap.as_f32().add(i * max_b * EMB).cast_const() }).collect();
                mix_norm(&r_rows, &sp.xh_ue_ref, false)?;
                if i32::from(ue.rate.ka) * 2 + i32::from(ue.rate.halfk) == 8 {
                    mix_norm(&fin_rows, &sp.xh_ue_fin, true)?;
                    sk::dense_gemv_sf_ch2_dual_ka4_b(&ue.trel, &sp.xh_ue_fin, &sp.xh_ue_ref, &ue.svh, &sp.logits, ref_logits, ue.k, ue.n, ue.rate, bsz, &self.stream)?;
                    dual_done = true;
                } else {
                    sk::dense_gemv_sf_ch2_b(&ue.trel, &sp.xh_ue_ref, &ue.svh, ref_logits, &self.sc.t, &self.sc.head_ctr, ue.k, ue.n, ue.rate, 1, bsz, &self.stream)?;
                }
            }
        }
        if !dual_done {
            mix_norm(&fin_rows, &sp.xh_ue_fin, true)?;
            sk::dense_gemv_sf_ch2_b(&ue.trel, &sp.xh_ue_fin, &ue.svh, &sp.logits, &self.sc.t, &self.sc.head_ctr, ue.k, ue.n, ue.rate, 1, bsz, &self.stream)?;
        }
        if let Some(s) = self.loopcd.as_ref().filter(|s| s.cfg.mode != crate::loopcd::Mode::Hidden) {
            if let Some(ref_logits) = &sp.ref_logits {
                let w = (s.cfg.mode == crate::loopcd::Mode::Adaptive).then_some(sp.loopcd_weight.as_ref()).flatten();
                sk::loopcd_b(&sp.logits, ref_logits, s.mask.as_ref(), w, VOCAB, LOGITS_PAD, s.cfg.omega, false, bsz, &self.stream)?;
            }
        }
        ink::softcap(&sp.logits, bsz * LOGITS_PAD, self.cfg.softcap, &self.stream)
    }
}

impl InklingEngine {
    /// The ragged verifier kernels are FP16-only. Run the same block through
    /// exact single-token feeds while filling the per-row conv snapshots and
    /// MTP taps that [`Self::rollback_spec`] and `ctx_append` consume.
    fn verify_block_greedy_k8v4(&mut self, tokens: &[u32]) -> Result<Vec<u32>> {
        let rows = self.verify_block_sequential_k8v4(tokens, Head::Greedy)?;
        Ok(rows.into_iter().map(|row| row.0).collect())
    }

    fn verify_block_logits_k8v4(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let mut out = Vec::with_capacity(tokens.len() * VOCAB);
        for (_, logits) in self.verify_block_sequential_k8v4(tokens, Head::Yes)? {
            out.extend_from_slice(&logits.expect("Head::Yes returns logits"));
        }
        Ok(out)
    }

    fn verify_block_sequential_k8v4(
        &mut self,
        tokens: &[u32],
        head: Head,
    ) -> Result<Vec<(u32, Option<Vec<f32>>)>> {
        let bsz = tokens.len();
        let pos0 = self.pos;
        let swa_row0 = self.swa_row();
        let sp = self.spec.as_mut().expect("spec initialized");
        sp.last_pos0 = pos0;
        sp.last_swa_row0 = swa_row0;
        sp.last_bsz = bsz;
        sp.capture_mtp = true;
        let result = (|| -> Result<Vec<(u32, Option<Vec<f32>>)>> {
            let mut rows = Vec::with_capacity(bsz);
            for (b, &token) in tokens.iter().enumerate() {
                let logits = self.feed(token, head)?;
                rows.push((self.greedy_id, logits));
                if b > 0 {
                    if let Some(mtp) = self.mtp.as_ref() {
                        for tap in 0..4 {
                            let base = tap * mtp.max_b() * EMB;
                            let src = erng(&mtp.tap_buf(), base, EMB);
                            let dst = erng(&mtp.tap_buf(), base + b * EMB, EMB);
                            self.d2d(&dst, &src, EMB)?;
                        }
                    }
                }
                if b + 1 < bsz {
                    let sp = self.spec.as_ref().expect("spec initialized");
                    for v in 0..self.visits.len() {
                        let a = erng(&sp.conv_a_snap[v], b * 3 * EMB, 3 * EMB);
                        let f = erng(&sp.conv_f_snap[v], b * 3 * EMB, 3 * EMB);
                        let k = erng(&sp.conv_kv_snap[v], b * 6 * 1024, 6 * 1024);
                        self.d2d(&a, &self.conv_a[v], 3 * EMB)?;
                        self.d2d(&f, &self.conv_f[v], 3 * EMB)?;
                        self.d2d(&k, &self.kv_conv[v], 6 * 1024)?;
                    }
                }
            }
            Ok(rows)
        })();
        if let Some(sp) = self.spec.as_mut() {
            sp.capture_mtp = false;
        }
        result
    }
}
