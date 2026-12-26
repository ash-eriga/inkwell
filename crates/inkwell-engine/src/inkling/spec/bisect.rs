//! Test-only stage-by-stage row-0 bisect comparing `verify_block(B)` against
//! eager serial `B = 1`.

use inkwell_core::Result;
use inkwell_cuda::inkling::{self as ink, spec as sk};
use inkwell_cuda::DeviceSlice;

use super::super::helpers::{f32s, rms_ng};
use super::super::weights::{bf16_to_f32, erng, f32_bytes};
use super::super::{Head, InklingEngine};
use super::{EMB, VOCAB};

impl InklingEngine {
    #[expect(clippy::too_many_lines, reason = "one-shot stage bisect helper for parity debugging")]
    pub(super) fn debug_bisect_verify_row0(&mut self, prefill_ids: &[u32], block: &[u32]) -> Result<()> {
        let bsz = block.len();
        let seed = block[0];
        let pull = |eng: &mut Self, d: &DeviceSlice, n: usize| -> Result<Vec<f32>> {
            let pin = Self::d2h(&mut eng.down, &eng.stream, &[(d, n)])?;
            let out = f32s(&pin.as_slice()[..n * 4]);
            eng.down.reset();
            Ok(out)
        };
        let first_diff = |got: &[f32], want: &[f32]| -> Option<(usize, f32, f32, i64)> {
            let i = (0..want.len()).find(|&i| got[i].to_bits() != want[i].to_bits())?;
            let ulp = i64::from(got[i].to_bits()) - i64::from(want[i].to_bits());
            Some((i, got[i], want[i], ulp))
        };

        // Pass 1: B=1 eager
        self.reset();
        self.prefill(prefill_ids)?;
        let pos0 = self.pos;
        let swa_row0 = self.reserve_swa_rows(1)?;
        let off = self.ws.embed_off + seed as usize * 4608;
        let cur_init = bf16_to_f32(&self.ws.embed[off..off + 4608]);
        let mut normed = vec![0f32; EMB];
        rms_ng(&cur_init, &mut normed);
        let emb0: Vec<f32> = (0..EMB).map(|i| normed[i] * self.ws.tok_norm[i]).collect();
        let mut ipos = pos0.to_le_bytes().to_vec();
        ipos.extend_from_slice(&u32::try_from(swa_row0).unwrap_or(u32::MAX).to_le_bytes());
        Self::h2d(&mut self.up, &self.stream, &[(self.sc.cur, f32_bytes(&emb0)), (self.sc.pos_dev, ipos)])?;
        self.block_slots.clear();
        self.bank_next = 0;
        self.bank_out_ix = 0;
        self.bank_out_active = None;
        let visits = self.visits.clone();
        let mut b1_snaps: Vec<[Vec<f32>; 8]> = Vec::with_capacity(visits.len());
        let mut loop_entered = false;
        for (v, &(layer, pass)) in visits.iter().enumerate() {
            if pass >= 1 && layer == self.cfg.loop_start {
                if !loop_entered {
                    self.d2d(&self.sc.prelude, &self.sc.cur, EMB)?;
                    self.prelude_slots = self.block_slots.clone();
                    loop_entered = true;
                }
                if pass >= 2 {
                    let k = self.bank_out_ix % 6;
                    self.bank_out_ix += 1;
                    self.bank_slots = self.block_slots[self.prelude_slots.len() + 1..].to_vec();
                    self.d2d(&erng(&self.sc.bank_outs, k * EMB, EMB), &self.sc.cur, EMB)?;
                    self.d2d(&self.sc.cur, &self.sc.prelude, EMB)?;
                    self.block_slots = self.prelude_slots.clone();
                    self.bank_out_active = Some(k);
                }
            }
            let msgs = if pass >= 2 {
                let i = (layer - self.cfg.loop_start) as usize;
                let rows: Vec<*const f32> = self.bank_slots.iter()
                    .map(|&s| unsafe { self.sc.bank.as_f32().add(s * EMB).cast_const() })
                    .chain(std::iter::once(unsafe { self.sc.bank_outs.as_f32().add(self.bank_out_active.unwrap_or(0) * EMB).cast_const() }))
                    .collect();
                let (qoff, _) = self.ws.g_msg_query(4 * i);
                ink::mix_ptrs(&rows, &erng(&self.ws.glue_dev, qoff, 4 * EMB), &self.sc.msgs, EMB, rows.len(), 4, 1.0 / (EMB as f32).sqrt(), &self.stream)?;
                true
            } else { false };
            self.visit(layer, v, v, msgs)?;
            if pass > 0 && layer + 1 == self.cfg.loop_end { self.loopcd_boundary(pass, Head::Yes)?; }
            let sc = self.sc.as_ref();
            let (in0, attn_out, wo_out, fcur, fcur_n, route_out, moe_out, cur) =
                (sc.in0, sc.attn_out, sc.wo_out, sc.fcur, sc.fcur_n, sc.route_out, sc.moe_out, sc.cur);
            b1_snaps.push([
                pull(self, &in0, EMB)?, pull(self, &attn_out, 3072)?, pull(self, &wo_out, EMB)?,
                pull(self, &fcur, EMB)?, pull(self, &fcur_n, EMB)?, pull(self, &route_out, 16)?,
                pull(self, &moe_out, EMB)?, pull(self, &cur, EMB)?,
            ]);
        }
        self.up.ring.reset();
        let b1_logits = { let logits = self.sc.logits; self.head()?; pull(self, &logits, VOCAB)? };
        let b1_cur_h = { let ch = self.sc.cur_h; pull(self, &ch, EMB)? };

        // Pass 2: B=bsz verify_block row 0
        self.reset();
        self.prefill(prefill_ids)?;
        let swa_row0 = self.reserve_swa_rows(bsz)?;
        let mut emb = Vec::with_capacity(bsz * EMB);
        for &id in block {
            let o = self.ws.embed_off + id as usize * 4608;
            let row = bf16_to_f32(&self.ws.embed[o..o + 4608]);
            rms_ng(&row, &mut normed);
            for i in 0..EMB { emb.push(normed[i] * self.ws.tok_norm[i]); }
        }
        let taus: Vec<f32> = (0..bsz).map(|b| {
            #[expect(clippy::cast_precision_loss, reason = "positions < 2^24 exact in f32")]
            let p = (pos0 as usize + b).max(8192) as f32;
            1.0 + 0.1 * (p / 8192.0).ln()
        }).collect();
        let mut sp = self.spec.take().expect("spec enabled");
        let max_b = sp.max_b;
        let nkv0_bytes: Vec<u8> = visits.iter().flat_map(|&(layer, _)| {
            let nkv0 = if self.cfg.is_full_attn(layer) { pos0 as usize + 1 } else { (pos0 as usize + 1).min(self.cfg.swa as usize) };
            u32::try_from(nkv0).unwrap_or(u32::MAX).to_le_bytes()
        }).collect();
        let res = (|| -> Result<()> {
            Self::h2d(&mut self.up, &self.stream, &[
                (sp.cur, f32_bytes(&emb)), (sp.pos0_dev, pos0.to_le_bytes().to_vec()),
                (sp.swa_row0_dev, u32::try_from(swa_row0).unwrap_or(u32::MAX).to_le_bytes().to_vec()),
                (sp.tau_b_dev, f32_bytes(&taus)), (sp.nkv0_all, nkv0_bytes),
            ])?;
            self.block_slots.clear();
            self.prelude_slots.clear();
            self.bank_slots.clear();
            self.bank_next = 0;
            self.bank_out_ix = 0;
            self.bank_out_active = None;
            let (mut loop_entered, mut ref_rows) = (false, 0usize);
            let names = ["in0", "attn_out", "wo_out", "fcur", "fcur_n", "route_out", "moe_out", "cur"];
            for (v, &(layer, pass)) in visits.iter().enumerate() {
                if pass >= 1 && layer == self.cfg.loop_start {
                    if !loop_entered {
                        self.d2d(&sp.prelude, &sp.cur, bsz * EMB)?;
                        self.prelude_slots = self.block_slots.clone();
                        loop_entered = true;
                    }
                    if pass >= 2 {
                        let k = self.bank_out_ix % 6;
                        self.bank_out_ix += 1;
                        self.bank_slots = self.block_slots[self.prelude_slots.len() + 1..].to_vec();
                        self.d2d(&erng(&sp.bank_outs, k * max_b * EMB, bsz * EMB), &sp.cur, bsz * EMB)?;
                        self.d2d(&sp.cur, &sp.prelude, bsz * EMB)?;
                        self.block_slots = self.prelude_slots.clone();
                        self.bank_out_active = Some(k);
                    }
                }
                let msgs = if pass >= 2 {
                    let i = (layer - self.cfg.loop_start) as usize;
                    let mut rows: Vec<*const f32> = self.bank_slots.iter()
                        .map(|&s| unsafe { sp.bank.as_f32().add(s * max_b * EMB).cast_const() }).collect();
                    let bout_k = self.bank_out_active.unwrap_or(0);
                    rows.push(unsafe { sp.bank_outs.as_f32().add(bout_k * max_b * EMB).cast_const() });
                    let (qoff, _) = self.ws.g_msg_query(4 * i);
                    sk::mix_ptrs_b(&rows, &erng(&self.ws.glue_dev, qoff, 4 * EMB), &sp.msgs, EMB, rows.len(), 4, bsz, 1.0 / (EMB as f32).sqrt(), &self.stream)?;
                    true
                } else { false };
                self.verify_visit(&mut sp, layer, v, v, bsz, pos0, msgs)?;
                if pass > 0 && layer + 1 == self.cfg.loop_end {
                    self.verify_loopcd_boundary(&sp, pass, Head::Yes, bsz, &mut ref_rows)?;
                }
                let sp_snaps = [
                    pull(self, &erng(&sp.in0, 0, EMB), EMB)?, pull(self, &erng(&sp.attn_out, 0, 3072), 3072)?,
                    pull(self, &erng(&sp.wo_out, 0, EMB), EMB)?, pull(self, &erng(&sp.fcur, 0, EMB), EMB)?,
                    pull(self, &erng(&sp.fcur_n, 0, EMB), EMB)?, pull(self, &erng(&sp.route_out, 0, 16), 16)?,
                    pull(self, &erng(&sp.moe_out, 0, EMB), EMB)?, pull(self, &erng(&sp.cur, 0, EMB), EMB)?,
                ];
                for (si, name) in names.iter().enumerate() {
                    if let Some((idx, g, w, ulp)) = first_diff(&sp_snaps[si], &b1_snaps[v][si]) {
                        eprintln!("[spec bisect] FIRST DIFF v={v} layer={layer} pass={pass} stage={name} idx={idx}: got={g} ({:#010x}) want={w} ({:#010x}) ulp={ulp}", g.to_bits(), w.to_bits());
                        return Ok(());
                    }
                }
            }
            self.verify_head_logits(&sp, Head::Yes, bsz, ref_rows)?;
            let sp_cur_h = pull(self, &erng(&sp.cur_h, 0, EMB), EMB)?;
            if let Some((idx, g, w, ulp)) = first_diff(&sp_cur_h, &b1_cur_h) {
                eprintln!("[spec bisect] FIRST DIFF head cur_h idx={idx}: got={g} ({:#010x}) want={w} ({:#010x}) ulp={ulp}", g.to_bits(), w.to_bits());
            } else {
                let sp_logits = pull(self, &erng(&sp.logits, 0, VOCAB), VOCAB)?;
                if let Some((idx, g, w, ulp)) = first_diff(&sp_logits, &b1_logits) {
                    eprintln!("[spec bisect] FIRST DIFF head logits idx={idx}: got={g} ({:#010x}) want={w} ({:#010x}) ulp={ulp}", g.to_bits(), w.to_bits());
                } else {
                    eprintln!("[spec bisect] B=2 row 0 matched B=1 eager 0 bit diffs!");
                }
            }
            Ok(())
        })();
        self.spec = Some(sp);
        self.up.ring.reset();
        res
    }
}
