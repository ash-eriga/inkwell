//! Residency-split ragged MoE execution (`gate+up`, epilogue, and `down`) for
//! host-paged visits.
//!
//! Because all `down.suh` sign/scale vectors stay permanently resident in VRAM
//! (`6.75 MiB`), resident experts execute `gate+up -> epilogue -> down GEMV`
//! immediately while `pool.h2d` transfers missing weights. Missing experts run
//! their `gate+up -> epilogue` as soon as their `gate+up` bytes arrive
//! (`ev_gu_hi`, `ev_gu`), and their `down GEMV` as soon as their `down` group
//! arrives (`ev_dn_hi`, `ev_dn`). Every consumer row is computed once by the
//! same arithmetic and reduced in exact slot order `0..7`, so output bits are
//! identical to the unsplit path.

use inkwell_core::Result;
use inkwell_cuda::inkling::spec::{self as sk, MoeRaggedBuckets, MoeResidency};
use inkwell_cuda::CudaStream;

use super::super::residency::ExpertPool;
use super::paged::{stage_ragged_paged_m1_gu, PagedPrep};
use super::paged_stage::stage_ragged_paged_down;
use super::{SpecState, EMB};

/// Run the complete ragged MoE stage (`gate+up`, epilogue, `down`, and exact
/// slot-ordered weighted sum) for a host-paged visit.
#[expect(clippy::too_many_arguments, reason = "forwards visit metadata, SiTU constants, and stream")]
pub(super) fn run_paged_moe_split(
    pool: &mut ExpertPool,
    prep: &mut PagedPrep,
    sp: &SpecState,
    layer_ix: usize,
    bsz: usize,
    situ_beta: f32,
    situ_linear_beta: f32,
    stream: &CudaStream,
) -> Result<()> {
    let meta = sp.meta();
    if !prep.has_any_h2d {
        let buckets = sp.buckets(Some(prep.m_cnt));
        sk::moe_ragged_had_in(&sp.fcur_n, meta, &sp.xh_g, &sp.xh_u, EMB, bsz, stream)?;
        sk::moe_ragged_gemv_s_bucketed(
            meta, Some(buckets), &sp.xh_g, Some(&sp.xh_u), &sp.t_g, Some(&sp.t_u),
            144, 72, true, sp.max_u, bsz, stream,
        )?;
        sk::moe_ragged_epilogue_gu_had_in(
            &sp.t_g, &sp.t_u, meta, &sp.xh_d, 1152, bsz, situ_beta, situ_linear_beta, stream,
        )?;
        sk::moe_ragged_gemv_s_bucketed(
            meta, Some(buckets), &sp.xh_d, None, &sp.t_d, None,
            72, 144, false, sp.max_u, bsz, stream,
        )?;
        return sk::moe_ragged_had_out_wsum(&sp.t_d, meta, &sp.route_out, &sp.moe_out, EMB, bsz, stream);
    }

    let launch_gu = |buckets: MoeRaggedBuckets<'_>, side: MoeResidency, m_lo: usize, m_hi: usize| -> Result<()> {
        sk::moe_ragged_had_in_range(
            &sp.fcur_n, meta, &sp.xh_g, &sp.xh_u, EMB, bsz, m_lo, m_hi,
            Some((&sp.u_is_miss, side)), stream,
        )?;
        sk::moe_ragged_gemv_s_bucketed_range(
            meta, Some(buckets), &sp.xh_g, Some(&sp.xh_u), &sp.t_g, Some(&sp.t_u),
            144, 72, true, sp.max_u, m_lo, m_hi, stream,
        )
    };
    let launch_epi = |side: MoeResidency, m_lo: usize, m_hi: usize| -> Result<()> {
        sk::moe_ragged_epilogue_gu_had_in_range(
            &sp.t_g, &sp.t_u, meta, &sp.xh_d, 1152, bsz, situ_beta, situ_linear_beta,
            m_lo, m_hi, Some((&sp.u_is_miss, side)), stream,
        )
    };
    let launch_dn = |buckets: MoeRaggedBuckets<'_>, m_lo: usize, m_hi: usize| -> Result<()> {
        sk::moe_ragged_gemv_s_bucketed_range(
            meta, Some(buckets), &sp.xh_d, None, &sp.t_d, None,
            72, 144, false, sp.max_u, m_lo, m_hi, stream,
        )
    };
    let (hits, misses) = (sp.hit_buckets(prep.hit_m_cnt), sp.miss_buckets(prep.miss_m_cnt));
    let has_hits = prep.hit_m_cnt.iter().any(|&n| n > 0);

    // 1. Resident experts wait for nothing (`Overflow` rows are already in the
    //    pinned ring; `down.suh` is permanently VRAM-resident).
    if has_hits {
        launch_gu(hits, MoeResidency::Hit, 1, 4)?;
    }
    // 2. Queue `m == 1` gate+up while the GPU starts resident work.
    stage_ragged_paged_m1_gu(pool, prep, layer_ix)?;
    // 3. Complete resident epilogue + down GEMV immediately (overlaps `m == 1`
    //    gate+up and all `down` H2D transfers).
    if has_hits {
        launch_epi(MoeResidency::Hit, 1, 4)?;
        launch_dn(hits, 1, 4)?;
    }
    // 4. Queue `down` halves (`m >= 2` -> `ev_dn_hi`, then `m == 1` -> `ev_dn`).
    stage_ragged_paged_down(pool, prep, layer_ix)?;
    // 5. Missing `m >= 2`: gate+up + epilogue (using resident `down.suh`).
    if prep.has_hi_h2d {
        stream.wait_event(&pool.ev_gu_hi)?;
        launch_gu(misses, MoeResidency::Miss, 2, 4)?;
        launch_epi(MoeResidency::Miss, 2, 4)?;
    }
    // 6. Missing `m == 1`: gate+up + epilogue (using resident `down.suh`).
    if prep.has_m1_h2d {
        stream.wait_event(&pool.ev_gu)?;
        launch_gu(misses, MoeResidency::Miss, 1, 1)?;
        launch_epi(MoeResidency::Miss, 1, 1)?;
    }
    // 7. Missing `m >= 2` down GEMV (overlaps `m == 1` down H2D).
    if prep.has_hi_h2d {
        stream.wait_event(&pool.ev_dn_hi)?;
        launch_dn(misses, 2, 4)?;
    }
    // 8. Missing `m == 1` down GEMV.
    if prep.has_m1_h2d {
        stream.wait_event(&pool.ev_dn)?;
        launch_dn(misses, 1, 1)?;
    }
    // 9. Exact slot-ordered (0..7) down had_out + weighted sum.
    sk::moe_ragged_had_out_wsum(&sp.t_d, meta, &sp.route_out, &sp.moe_out, EMB, bsz, stream)
}
