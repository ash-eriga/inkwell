//! Per-visit placement for the `B = 1` host-paged `MoE` path, decided before
//! any DMA is queued.

use inkwell_cuda::DeviceSlice;

use super::super::paged_host::{AdmitPolicy, PagedHost};
use super::super::spec::H2dJob;
use super::super::weights::ExpertGeom;
use crate::inkling_host_pager::SlotPlacement;

/// Where one visit's missing experts go.
#[derive(Default)]
pub(super) struct VisitPlan {
    /// Experts copied into VRAM (cache slot or ephemeral stage slot).
    pub(super) jobs: [H2dJob; 8],
    pub(super) n_jobs: usize,
    /// Experts the kernels read from the pinned host ring.
    pub(super) host_ov: [usize; 8],
    pub(super) n_host_ov: usize,
    pub(super) desc: [(usize, [u64; 9]); 8],
    pub(super) n_desc: usize,
    /// Whether the staged bytes fit the ring at once, so halves can be split.
    pub(super) fits_ring: bool,
}

impl VisitPlan {
    fn push_job(&mut self, layer_ix: usize, expert: usize, dst: *mut u8, g: &ExpertGeom, admit: AdmitPolicy) {
        self.jobs[self.n_jobs] = H2dJob { expert, dst, admit };
        self.n_jobs += 1;
        self.push_desc(layer_ix, expert, dst as usize, g);
    }

    pub(super) fn push_desc(&mut self, layer_ix: usize, expert: usize, eb: usize, g: &ExpertGeom) {
        let mut row = [0u64; 9];
        for (k, slot) in row.iter_mut().enumerate() {
            *slot = (eb + g.off[k]) as u64;
        }
        self.desc[self.n_desc] = ((layer_ix * 128 + expert) * 9, row);
        self.n_desc += 1;
    }
}

pub(super) fn plan_visit(
    ph: &mut PagedHost,
    lgeom: &[ExpertGeom],
    cache: *mut u8,
    layer_ix: usize,
    kv_slot: usize,
    vram_stage: Option<(DeviceSlice, usize)>,
    ids: &[usize],
) -> VisitPlan {
    let placements = if vram_stage.is_some() || ph.pager.has_arena() {
        let smart_ref = ph.smart.as_ref();
        ph.pager.resolve_visit_gated_tiered(
            layer_ix, ids, &[1u8; 8], |e| lgeom[e].bytes,
            |l, e| smart_ref.map_or(2, |sm| sm.tier_rank((u32::try_from(l).unwrap_or(0), u32::try_from(e).unwrap_or(0)))),
        )
    } else {
        ph.pager.resolve_visit(layer_ix, ids, |e| lgeom[e].bytes)
    };
    let (stage_ptr, stage_slots, stage_stride) = vram_stage.map_or(
        (std::ptr::null_mut(), 0usize, 0usize),
        |(s, n)| (s.as_ptr(), n, s.len() / n.max(1)),
    );
    let (half_base, half_cap) = if stage_slots >= 32 {
        let half = stage_slots / 2;
        (if (kv_slot & 1) == 0 { 0 } else { half }, half)
    } else {
        (0, stage_slots)
    };
    let mut plan = VisitPlan::default();
    let mut seen = [false; 128];
    let mut miss_ids = [0usize; 8];
    let mut n_miss = 0usize;
    let mut ephem_ix = 0usize;
    for placement in placements {
        let (SlotPlacement::Fill { expert, .. } | SlotPlacement::Overflow { expert }) = placement else {
            continue;
        };
        if expert >= 128 || seen[expert] {
            continue;
        }
        seen[expert] = true;
        miss_ids[n_miss] = expert;
        n_miss += 1;
        let g = &lgeom[expert];
        let fill_admit = ph.fill_admit_policy();
        if let SlotPlacement::Fill { cache_off, evicted, .. } = placement {
            ph.note_vram_fill(layer_ix, expert, evicted);
            // SAFETY: `cache_off` is inside the VRAM pool covering `g.bytes`.
            plan.push_job(layer_ix, expert, unsafe { cache.add(cache_off) }, g, fill_admit);
        } else if ephem_ix < stage_slots && g.bytes <= stage_stride {
            let sv = if ephem_ix < half_cap { half_base + ephem_ix } else { (half_base + ephem_ix) % stage_slots };
            ephem_ix += 1;
            // SAFETY: `sv < stage_slots` and `g.bytes <= stage_stride`.
            plan.push_job(layer_ix, expert, unsafe { stage_ptr.add(sv * stage_stride) }, g, AdmitPolicy::Decode);
        } else {
            plan.host_ov[plan.n_host_ov] = expert;
            plan.n_host_ov += 1;
        }
    }
    if n_miss > 0 {
        ph.prefetch_experts(layer_ix, &miss_ids[..n_miss]);
    }
    if plan.n_jobs > 0 {
        let l = u32::try_from(layer_ix).unwrap_or(0);
        let ring_bytes = |e: usize| lgeom[e].bytes.next_multiple_of(256).max(256);
        let mut n_ring = plan.n_host_ov;
        let mut total: usize = plan.host_ov[..plan.n_host_ov].iter().map(|&e| ring_bytes(e)).sum();
        for job in &plan.jobs[..plan.n_jobs] {
            let key = (l, u32::try_from(job.expert).unwrap_or(0));
            if !ph.smart.as_ref().is_some_and(|sm| sm.has_direct_hit(key)) {
                total += ring_bytes(job.expert);
                n_ring += 1;
            }
        }
        plan.fits_ring = n_ring <= ph.stage_slots && total <= ph.stage.len();
        if plan.fits_ring {
            ph.ensure_contiguous_for_visit(total);
        }
    }
    plan
}
