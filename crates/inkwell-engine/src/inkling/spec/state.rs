//! Device workspace (`SpecState`) and setup helpers for `B = 2..=4` verify.

use inkwell_core::{Error, Result};
use inkwell_cuda::inkling::spec::{MoeRaggedBuckets, MoeRaggedMeta, MoeRaggedSplit, SPEC_MAX_B};
use inkwell_cuda::{sys, DeviceSlice};

use super::super::scratch::OwnedAllocs;
use super::super::weights::erng;
use super::super::InklingEngine;
use super::{EMB, LOGITS_PAD};

/// Device workspace for bit-exact `B = 2..=4` speculative verification.
pub(in crate::inkling) struct SpecState {
    pub(super) max_b: usize,
    pub(super) max_u: usize,
    pub(super) out_bstride: usize,
    // Residual & activation slabs (`[max_b][...]` or slot-major `[S][max_b][2304]`)
    pub(super) cur: DeviceSlice,
    pub(super) fcur: DeviceSlice,
    pub(super) fcur_n: DeviceSlice,
    pub(super) prelude: DeviceSlice,
    pub(super) in0: DeviceSlice,
    pub(super) in1: DeviceSlice,
    pub(super) in2: DeviceSlice,
    pub(super) wo_out: DeviceSlice,
    pub(super) moe_out: DeviceSlice,
    pub(super) cur_h: DeviceSlice,
    pub(super) bank: DeviceSlice,
    pub(super) bank_outs: DeviceSlice,
    pub(super) msgs: DeviceSlice,
    pub(super) gate_all: DeviceSlice,
    pub(super) attn_out: DeviceSlice,
    pub(super) gate_lin: DeviceSlice,
    pub(super) dynkv: DeviceSlice,
    pub(super) qkvr_proj: DeviceSlice,
    pub(super) qkvr_out: DeviceSlice,
    pub(super) xh_proj: DeviceSlice,
    pub(super) xh_wo: DeviceSlice,
    pub(super) xh_ue_fin: DeviceSlice,
    pub(super) xh_ue_ref: DeviceSlice,
    pub(super) dense_ws: DeviceSlice,
    pub(super) part: DeviceSlice,
    pub(super) zeros: DeviceSlice,
    pub(super) route_out: DeviceSlice,
    pub(super) arg_id: DeviceSlice,
    pub(super) arg_val: DeviceSlice,
    pub(super) logits: DeviceSlice,
    pub(super) ref_logits: Option<DeviceSlice>,
    pub(super) loopcd_snap: Option<DeviceSlice>,
    pub(super) loopcd_weight: Option<DeviceSlice>,
    // Per-block device scalars
    pub(super) pos0_dev: DeviceSlice,
    pub(super) swa_row0_dev: DeviceSlice,
    pub(super) nkv0_all: DeviceSlice,
    pub(super) tau_b_dev: DeviceSlice,
    // Whole-round CUDA graph executables, indexed as [bsz - 2][head_slot].
    pub(super) spec_exec: [[Option<sys::cudaGraphExec_t>; 3]; 3],
    // Per-visit Pre-MoE CUDA graph executables for Desktop `Paged` mode.
    pub(super) paged_pre_exec: [Vec<Option<sys::cudaGraphExec_t>>; 3],
    // Ragged MoE workspace
    pub(super) ids_compact: DeviceSlice,
    pub(super) d_n_union: DeviceSlice,
    pub(super) u_ids: DeviceSlice,
    pub(super) u_off: DeviceSlice,
    pub(super) u_tok: DeviceSlice,
    pub(super) u_slot: DeviceSlice,
    pub(super) u_of_c: DeviceSlice,
    pub(super) bs_to_c: DeviceSlice,
    pub(super) bs_to_u: DeviceSlice,
    pub(super) d_m_cnt: DeviceSlice,
    pub(super) u_m_list: DeviceSlice,
    // The same buckets split by residency (`Paged` mode)
    pub(super) hit_m_cnt: DeviceSlice,
    pub(super) hit_m_list: DeviceSlice,
    pub(super) miss_m_cnt: DeviceSlice,
    pub(super) miss_m_list: DeviceSlice,
    pub(super) u_is_miss: DeviceSlice,
    pub(super) desc_stage: DeviceSlice,
    pub(super) u_rows: DeviceSlice,
    pub(super) u_rates: DeviceSlice,
    pub(super) mm_u: DeviceSlice,
    pub(super) xh_g: DeviceSlice,
    pub(super) xh_u: DeviceSlice,
    pub(super) t_g: DeviceSlice,
    pub(super) t_u: DeviceSlice,
    pub(super) xh_d: DeviceSlice,
    pub(super) t_d: DeviceSlice,
    // Per-visit conv rollback snapshots (`(max_b - 1)` snapshots each)
    pub(super) conv_a_snap: Vec<DeviceSlice>,
    pub(super) conv_f_snap: Vec<DeviceSlice>,
    pub(super) conv_kv_snap: Vec<DeviceSlice>,
    // Starting position / SWA row of the most recent verify block (for rollback)
    pub(super) last_pos0: u32,
    pub(super) last_swa_row0: usize,
    pub(super) last_bsz: usize,
    /// Sequential K8V4 verify feeds must not append drafter context until the
    /// accepted prefix is known (`rollback_spec` + `ctx_append`).
    pub(in crate::inkling) capture_mtp: bool,
    /// Per-draft acceptance EMA for paged adaptive depth selection.
    pub(super) acc_ema: f32,
    pub(super) bytes: usize,
    _allocs: OwnedAllocs,
}

impl SpecState {
    pub(super) fn alloc(
        max_b: usize,
        max_ctx: usize,
        n_visits: usize,
        has_loopcd: bool,
        has_ref_logits: bool,
    ) -> Result<Self> {
        if !(2..=SPEC_MAX_B).contains(&max_b) {
            return Err(Error::Invalid(format!("spec max_b {max_b} outside 2..={SPEC_MAX_B}")));
        }
        let mut mem = OwnedAllocs::new();
        let max_u = 8 * max_b;
        let max_c = 8 * max_b;
        let out_bstride = 5504 + 24 * (max_ctx + max_b);
        let nchunks = if max_ctx + max_b <= 4096 {
            (max_ctx + max_b).div_ceil(128).max(8)
        } else {
            (max_ctx + max_b).div_ceil(256).max(32)
        };
        let zeros = mem.alloc_f32(max_ctx + max_b + 2)?;
        let null_st: sys::cudaStream_t = std::ptr::null_mut();
        sys::memset_async(zeros.as_ptr().cast(), 0, zeros.len(), null_st)?;

        // Dense split-K scratch: 6 projections (wq, wk, wv, wr, wg, wo).
        let dense_ws_elems = max_b * 8 * (3072 + 1024 + 1024 + 384 + 3072 + 2304) + 6 * 512;
        let dense_ws = mem.alloc_f32(dense_ws_elems)?;
        sys::memset_async(dense_ws.as_ptr().cast(), 0, dense_ws.len(), null_st)?;

        let mm_u = mem.alloc_i32(128 * 2 * max_u)?;
        sys::memset_async(mm_u.as_ptr().cast(), 0xFF, mm_u.len(), null_st)?;

        let ref_logits = if has_ref_logits { Some(mem.alloc_f32(max_b * LOGITS_PAD)?) } else { None };
        let loopcd_snap = if has_loopcd { Some(mem.alloc_f32(33 * max_b * EMB)?) } else { None };
        let loopcd_weight = if has_ref_logits { Some(mem.alloc_f32(max_b)?) } else { None };

        let mut conv_a_snap = Vec::with_capacity(n_visits);
        let mut conv_f_snap = Vec::with_capacity(n_visits);
        let mut conv_kv_snap = Vec::with_capacity(n_visits);
        for _ in 0..n_visits {
            conv_a_snap.push(mem.alloc_f32((max_b - 1) * 3 * EMB)?);
            conv_f_snap.push(mem.alloc_f32((max_b - 1) * 3 * EMB)?);
            conv_kv_snap.push(mem.alloc_f32((max_b - 1) * 6 * 1024)?);
        }
        sys::stream_sync(null_st)?;

        let st = Self {
            max_b, max_u, out_bstride,
            cur: mem.alloc_f32(max_b * EMB)?,
            fcur: mem.alloc_f32(max_b * EMB)?,
            fcur_n: mem.alloc_f32(max_b * EMB)?,
            prelude: mem.alloc_f32(max_b * EMB)?,
            in0: mem.alloc_f32(max_b * EMB)?,
            in1: mem.alloc_f32(max_b * EMB)?,
            in2: mem.alloc_f32(max_b * EMB)?,
            wo_out: mem.alloc_f32(max_b * EMB)?,
            moe_out: mem.alloc_f32(max_b * EMB)?,
            cur_h: mem.alloc_f32(max_b * EMB)?,
            bank: mem.alloc_f32(32 * max_b * EMB)?,
            bank_outs: mem.alloc_f32(6 * max_b * EMB)?,
            msgs: mem.alloc_f32(max_b * 4 * EMB)?,
            gate_all: mem.alloc_f32(max_b * 256)?,
            attn_out: mem.alloc_f32(max_b * 3072)?,
            gate_lin: mem.alloc_f32(max_b * 3072)?,
            dynkv: mem.alloc_f32(max_b * 64)?,
            qkvr_proj: mem.alloc_f32(max_b * 5 * 3072)?,
            qkvr_out: mem.alloc_f32(max_b * out_bstride)?,
            xh_proj: mem.alloc_f32(max_b * 5 * EMB)?,
            xh_wo: mem.alloc_f32(max_b * 3072)?,
            xh_ue_fin: mem.alloc_f32(max_b * EMB)?,
            xh_ue_ref: mem.alloc_f32(max_b * EMB)?,
            dense_ws,
            part: mem.alloc_f32(max_b * 24 * nchunks * 130)?,
            zeros,
            route_out: mem.alloc_f32(max_b * 16)?,
            arg_id: mem.alloc_i32(max_b)?,
            arg_val: mem.alloc_f32(max_b)?,
            logits: mem.alloc_f32(max_b * LOGITS_PAD)?,
            ref_logits, loopcd_snap, loopcd_weight,
            pos0_dev: mem.alloc_i32(1)?,
            swa_row0_dev: mem.alloc_i32(1)?,
            nkv0_all: mem.alloc_i32(n_visits)?,
            tau_b_dev: mem.alloc_f32(max_b)?,
            spec_exec: [[None; 3]; 3],
            paged_pre_exec: [
                vec![None; n_visits],
                vec![None; n_visits],
                vec![None; n_visits],
            ],
            ids_compact: mem.alloc_i32(max_c)?,
            d_n_union: mem.alloc_i32(1)?,
            u_ids: mem.alloc_i32(max_u)?,
            u_off: mem.alloc_i32(max_u + 1)?,
            u_tok: mem.alloc_i32(max_c)?,
            u_slot: mem.alloc_i32(max_c)?,
            u_of_c: mem.alloc_i32(max_c)?,
            bs_to_c: mem.alloc_i32(max_c)?,
            bs_to_u: mem.alloc_i32(max_c)?,
            d_m_cnt: mem.alloc_i32(4)?,
            u_m_list: mem.alloc_i32(4 * max_u)?,
            hit_m_cnt: mem.alloc_i32(4)?,
            hit_m_list: mem.alloc_i32(4 * max_u)?,
            miss_m_cnt: mem.alloc_i32(4)?,
            miss_m_list: mem.alloc_i32(4 * max_u)?,
            u_is_miss: mem.alloc_bytes(max_u)?,
            desc_stage: mem.alloc_bytes(max_u * 80)?,
            u_rows: mem.alloc_bytes(max_u * 9 * 8)?,
            u_rates: mem.alloc_bytes(max_u * 6)?,
            mm_u,
            xh_g: mem.alloc_f32(max_c * EMB)?,
            xh_u: mem.alloc_f32(max_c * EMB)?,
            t_g: mem.alloc_f32(max_c * 1152)?,
            t_u: mem.alloc_f32(max_c * 1152)?,
            xh_d: mem.alloc_f32(max_c * 1152)?,
            t_d: mem.alloc_f32(max_c * EMB)?,
            conv_a_snap, conv_f_snap, conv_kv_snap,
            last_pos0: 0, last_swa_row0: 0, last_bsz: 0, capture_mtp: false, acc_ema: 0.65, bytes: 0,
            _allocs: mem,
        };
        let bytes = st.total_bytes();
        Ok(Self { bytes, ..st })
    }

    /// Device bytes [`Self::alloc`] requests, without touching the device.
    pub(in crate::inkling) fn size_estimate(
        max_b: usize,
        max_ctx: usize,
        n_visits: usize,
        has_loopcd: bool,
        has_ref_logits: bool,
    ) -> usize {
        if !(2..=SPEC_MAX_B).contains(&max_b) {
            return 0;
        }
        let max_u = 8 * max_b;
        let max_c = 8 * max_b;
        let out_bstride = 5504 + 24 * (max_ctx + max_b);
        let nchunks = if max_ctx + max_b <= 4096 {
            (max_ctx + max_b).div_ceil(128).max(8)
        } else {
            (max_ctx + max_b).div_ceil(256).max(32)
        };
        let mut w = max_ctx + max_b + 2;
        w += max_b * 8 * (3072 + 1024 + 1024 + 384 + 3072 + 2304) + 6 * 512;
        w += 128 * 2 * max_u;
        if has_ref_logits { w += max_b * LOGITS_PAD + max_b; }
        if has_loopcd { w += 33 * max_b * EMB; }
        w += n_visits * ((max_b - 1) * 3 * EMB * 2 + (max_b - 1) * 6 * 1024);
        w += 10 * max_b * EMB + 32 * max_b * EMB + 6 * max_b * EMB + max_b * 4 * EMB;
        w += max_b * (256 + 3072 * 2 + 64 + 5 * 3072 + out_bstride + 5 * EMB + 3072 + EMB * 2
            + 24 * nchunks * 130 + 16 + 2 + LOGITS_PAD);
        w += 2 + n_visits + max_b + max_c * 6 + 1 + max_u + max_u + 1 + 12 + 12 * max_u;
        w += max_c * EMB * 2 + max_c * 1152 * 3 + max_c * EMB;
        let bytes = max_u.max(256) + (max_u * 80).max(256) + (max_u * 72).max(256)
            + (max_u * 6).max(256);
        w * 4 + bytes
    }

    fn total_bytes(&self) -> usize {
        let mut s = self.cur.len() + self.fcur.len() + self.fcur_n.len() + self.prelude.len()
            + self.in0.len() + self.in1.len() + self.in2.len() + self.wo_out.len()
            + self.moe_out.len() + self.cur_h.len() + self.bank.len() + self.bank_outs.len()
            + self.msgs.len() + self.gate_all.len() + self.attn_out.len() + self.gate_lin.len()
            + self.dynkv.len() + self.qkvr_proj.len() + self.qkvr_out.len() + self.xh_proj.len()
            + self.xh_wo.len() + self.xh_ue_fin.len() + self.xh_ue_ref.len() + self.dense_ws.len()
            + self.part.len() + self.zeros.len() + self.route_out.len() + self.arg_id.len()
            + self.arg_val.len() + self.logits.len() + self.d_n_union.len() + self.u_ids.len()
            + self.u_off.len() + self.u_tok.len() + self.u_slot.len() + self.u_of_c.len()
            + self.bs_to_c.len() + self.bs_to_u.len() + self.d_m_cnt.len() + self.u_m_list.len()
            + self.desc_stage.len() + self.u_rows.len() + self.u_rates.len()
            + self.mm_u.len() + self.xh_g.len() + self.xh_u.len() + self.t_g.len() + self.t_u.len()
            + self.xh_d.len() + self.t_d.len() + self.ids_compact.len()
            + self.hit_m_cnt.len() + self.hit_m_list.len() + self.miss_m_cnt.len()
            + self.miss_m_list.len() + self.u_is_miss.len();
        s += self.ref_logits.as_ref().map_or(0, DeviceSlice::len);
        s += self.loopcd_snap.as_ref().map_or(0, DeviceSlice::len);
        s += self.loopcd_weight.as_ref().map_or(0, DeviceSlice::len);
        s += self.conv_a_snap.iter().map(DeviceSlice::len).sum::<usize>();
        s += self.conv_f_snap.iter().map(DeviceSlice::len).sum::<usize>();
        s += self.conv_kv_snap.iter().map(DeviceSlice::len).sum::<usize>();
        s += self.pos0_dev.len() + self.swa_row0_dev.len() + self.nkv0_all.len() + self.tau_b_dev.len();
        s
    }

    pub(in crate::inkling) fn destroy_execs(&mut self) {
        for row in &mut self.spec_exec {
            for slot in row {
                if let Some(exec) = slot.take() {
                    // SAFETY: owned by `InklingEngine`, called only after stream sync.
                    unsafe { sys::graph_exec_destroy(exec); }
                }
            }
        }
        for row in &mut self.paged_pre_exec {
            for slot in row {
                if let Some(exec) = slot.take() {
                    // SAFETY: owned by `InklingEngine`, called only after stream sync.
                    unsafe { sys::graph_exec_destroy(exec); }
                }
            }
        }
    }

    pub(super) fn buckets(&self, h_m_cnt: Option<[usize; 4]>) -> MoeRaggedBuckets<'_> {
        MoeRaggedBuckets {
            d_m_cnt: &self.d_m_cnt,
            u_m_list: &self.u_m_list,
            h_m_cnt,
        }
    }

    /// Residency split of [`Self::buckets`] for the experts in `miss_mask`.
    pub(super) fn split(&self, miss_mask: (u64, u64)) -> MoeRaggedSplit<'_> {
        MoeRaggedSplit {
            miss_mask,
            d_hit_cnt: &self.hit_m_cnt,
            u_hit_list: &self.hit_m_list,
            d_miss_cnt: &self.miss_m_cnt,
            u_miss_list: &self.miss_m_list,
            u_is_miss: &self.u_is_miss,
        }
    }

    pub(super) fn hit_buckets(&self, h_m_cnt: [usize; 4]) -> MoeRaggedBuckets<'_> {
        MoeRaggedBuckets {
            d_m_cnt: &self.hit_m_cnt,
            u_m_list: &self.hit_m_list,
            h_m_cnt: Some(h_m_cnt),
        }
    }

    pub(super) fn miss_buckets(&self, h_m_cnt: [usize; 4]) -> MoeRaggedBuckets<'_> {
        MoeRaggedBuckets {
            d_m_cnt: &self.miss_m_cnt,
            u_m_list: &self.miss_m_list,
            h_m_cnt: Some(h_m_cnt),
        }
    }

    pub(super) fn meta(&self) -> MoeRaggedMeta<'_> {
        MoeRaggedMeta {
            d_n_union: &self.d_n_union,
            u_ids: &self.u_ids,
            u_off: &self.u_off,
            u_tok: &self.u_tok,
            u_slot: &self.u_slot,
            u_of_c: &self.u_of_c,
            bs_to_c: &self.bs_to_c,
            bs_to_u: &self.bs_to_u,
            u_rows: &self.u_rows,
            u_rates: &self.u_rates,
        }
    }

    pub(super) fn dense_slot(&self, idx: usize) -> (DeviceSlice, DeviceSlice) {
        const NS: [usize; 6] = [3072, 1024, 1024, 384, 3072, 2304];
        let mut off = 0usize;
        for (i, &n) in NS.iter().enumerate() {
            let t_len = self.max_b * 8 * n;
            let ctr_len = 512;
            if i == idx {
                return (erng(&self.dense_ws, off, t_len), erng(&self.dense_ws, off + t_len, ctr_len));
            }
            off += t_len + ctr_len;
        }
        unreachable!("dense slot index 0..6")
    }

    /// Reset adaptive draft-depth state at the start of a fresh generation.
    /// Starts at `0.65` (`k = 2`): one clean `2/2` round promotes to `k = 3`
    /// (`0.776 >= 0.72`) while one rejection drops to `k = 1` (`0.52 < 0.58`).
    pub(in crate::inkling) fn reset_adaptive(&mut self) {
        self.acc_ema = 0.65;
    }

    /// Optimal draft depth `1..=max_k` for paged verification under the
    /// measured `B = 2..4` cost ratio (`1.00 : 1.24 : 1.39`).
    pub(super) fn adaptive_k(&self, max_k: usize) -> usize {
        adaptive_k_from_ema(self.acc_ema, max_k)
    }

    /// Update per-draft acceptance EMA from a finished round's Bernoulli
    /// outcomes (`accepted` hits plus 1 miss when `accepted < drafted`).
    pub(super) fn record_acceptance(&mut self, drafted: usize, accepted: usize) {
        self.acc_ema = update_acc_ema(self.acc_ema, drafted, accepted);
    }
}

pub(super) fn adaptive_k_from_ema(acc_ema: f32, max_k: usize) -> usize {
    let k = if acc_ema < 0.58 {
        1
    } else if acc_ema < 0.72 {
        2
    } else {
        3
    };
    k.min(max_k).max(1)
}

pub(super) fn update_acc_ema(mut acc_ema: f32, drafted: usize, accepted: usize) -> f32 {
    for _ in 0..accepted {
        acc_ema = 0.80 * acc_ema + 0.20;
    }
    if accepted < drafted {
        acc_ema *= 0.80;
    }
    acc_ema
}

#[cfg(test)]
mod adaptive_tests {
    use super::{adaptive_k_from_ema, update_acc_ema};

    #[test]
    fn adaptive_depth_tracks_acceptance_regimes() {
        let mut ema = 0.65f32;
        assert_eq!(adaptive_k_from_ema(ema, 3), 2);
        // One clean 2/2 round promotes immediately to k = 3.
        assert_eq!(adaptive_k_from_ema(update_acc_ema(ema, 2, 2), 3), 3);
        // One rejection drops immediately to k = 1.
        ema = update_acc_ema(ema, 2, 0);
        assert_eq!(adaptive_k_from_ema(ema, 3), 1);
        // High-acceptance structured code climbs back to 3.
        for _ in 0..4 {
            ema = update_acc_ema(ema, 2, 2);
        }
        assert_eq!(adaptive_k_from_ema(ema, 3), 3);
        assert_eq!(adaptive_k_from_ema(ema, 2), 2);
    }
}

impl InklingEngine {
    /// Allocate speculative verification workspace for blocks of up to `max_b`
    /// tokens (`2..=4`). Calling this when already enabled with `>= max_b` is a
    /// no-op.
    ///
    /// # Errors
    /// Invalid `max_b` or CUDA allocation failure.
    pub fn enable_spec(&mut self, max_b: usize) -> Result<()> {
        if self.spec.as_ref().is_some_and(|s| s.max_b >= max_b) {
            return Ok(());
        }
        let has_loopcd = self.loopcd.is_some();
        let has_ref_logits = self
            .loopcd
            .as_ref()
            .is_some_and(|s| s.cfg.mode != crate::loopcd::Mode::Hidden);
        let st = SpecState::alloc(max_b, self.max_ctx, self.visits.len(), has_loopcd, has_ref_logits)?;
        if let Some(mut old) = self.spec.replace(Box::new(st)) {
            let _ = self.stream.synchronize();
            old.destroy_execs();
        }
        Ok(())
    }

    pub(super) fn verify_graph_ok(&self) -> bool {
        !super::super::profile::PROF_GPU.load(std::sync::atomic::Ordering::Relaxed)
            && self.pool.uses_dev_pager()
            && self.cfg.swa as usize <= inkwell_cuda::inkling::EXACT_MAX_NKV
            && inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| {
                let gp = &cfg.inkling().graph_policy;
                gp.graphs && gp.token_graph
            })
    }

    /// Bytes currently allocated by the speculative verifier workspace (`0`
    /// when disabled).
    #[must_use]
    pub fn spec_vram_bytes(&self) -> usize {
        self.spec.as_ref().map_or(0, |s| s.bytes)
    }
}
