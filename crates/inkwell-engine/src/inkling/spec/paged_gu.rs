//! Residency-split `gate+up` launches for host-paged ragged MoE visits.
//!
//! Resident experts run while `pool.h2d` is still copying the missing ones,
//! which then follow in the order their copies land. Every consumer row is
//! computed once by the same kernels as an unsplit visit, so the output bits
//! do not depend on the split.

use inkwell_core::Result;
use inkwell_cuda::inkling::spec::{self as sk, MoeRaggedBuckets, MoeResidency};
use inkwell_cuda::CudaStream;

use super::super::residency::ExpertPool;
use super::paged::{stage_ragged_paged_m1_gu, PagedPrep};
use super::paged_stage::stage_ragged_paged_down;
use super::{SpecState, EMB};

/// Launch `gate+up` for every expert of the visit and stage the `down` halves.
/// The caller waits on `pool.ev_dn` before reading any `down` weight.
pub(super) fn run_paged_gate_up(
    pool: &mut ExpertPool,
    prep: &mut PagedPrep,
    sp: &SpecState,
    layer_ix: usize,
    bsz: usize,
    stream: &CudaStream,
) -> Result<()> {
    let meta = sp.meta();
    let launch = |buckets: MoeRaggedBuckets<'_>, side: MoeResidency, m_lo: usize, m_hi: usize| -> Result<()> {
        sk::moe_ragged_had_in_range(
            &sp.fcur_n, meta, &sp.xh_g, &sp.xh_u, EMB, bsz, m_lo, m_hi,
            Some((&sp.u_is_miss, side)), stream,
        )?;
        sk::moe_ragged_gemv_s_bucketed_range(
            meta, Some(buckets), &sp.xh_g, Some(&sp.xh_u), &sp.t_g, Some(&sp.t_u),
            144, 72, true, sp.max_u, m_lo, m_hi, stream,
        )
    };
    let (hits, misses) = (sp.hit_buckets(prep.hit_m_cnt), sp.miss_buckets(prep.miss_m_cnt));

    // Resident experts wait for nothing. Host `Overflow` experts count as
    // resident: their bytes were already in the pinned ring at resolve time.
    if prep.hit_m_cnt.iter().any(|&n| n > 0) {
        launch(hits, MoeResidency::Hit, 1, 4)?;
    }
    // Queue the `m == 1` copies while the GPU runs the hits.
    stage_ragged_paged_m1_gu(pool, prep, layer_ix)?;
    if prep.has_hi_h2d {
        stream.wait_event(&pool.ev_gu_hi)?;
        launch(misses, MoeResidency::Miss, 2, 4)?;
    }
    if prep.has_m1_h2d {
        stream.wait_event(&pool.ev_gu)?;
        launch(misses, MoeResidency::Miss, 1, 1)?;
    }
    stage_ragged_paged_down(pool, prep, layer_ix)
}
