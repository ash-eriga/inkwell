//! Pure-CPU VRAM activation residency planner and compact `u32` gather index
//! packer for Inkling macro-block prefill (`INKWELL_INK_MACRO_VRAM_ACT`).
//!
//! Free of CUDA/FFI dependencies so `clippy-driver --edition=2021 --test` can
//! verify budget, reserve, non-overlap, and index-packing invariants offline.

pub(super) const MACRO_ACT_EMB: usize = 2304;
pub(super) const MACRO_ACT_ROW_BYTES: usize = MACRO_ACT_EMB * 4;
pub(super) const DESKTOP_VRAM_RESERVE_BYTES: usize = 1024 << 20;
pub(super) const MACRO_VRAM_ACT_MARGIN_BYTES: usize = 64 << 20;
/// Dead `ch.c * EMB` FP32 slots in `ChunkScratch::alt` when `n_chunks > 2`
/// (`bank[8] + bank_outs[2] + cur + fcur_n + prelude`).
pub(super) const ALT_BORROW_SLOTS: usize = 13;
pub(super) const ROUTER_TOP_K: usize = 8;
pub(super) const GATHER_SKIP_IDX: u32 = u32::MAX;
pub(super) const GATHER_FIELD_MAX: usize = u16::MAX as usize;

/// Residency tier selected by [`plan_vram_act_residency`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ActPinTier {
    HostOnly,
    PartialFcurN,
    FullFcurN,
    FullFcurNPartialCur,
    FullFcurNAndCur,
}

/// Budget-aware plan for pinning macro-block `fcur_n` and `cur` FP32 planes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct VramActPlan {
    pub(super) tier: ActPinTier,
    pub(super) n_chunks: usize,
    pub(super) total_tokens: usize,
    pub(super) fcur_n_pinned: usize,
    pub(super) cur_pinned: usize,
    pub(super) borrowed_slots: usize,
    pub(super) extra_fcur_n_slots: usize,
    pub(super) extra_cur_slots: usize,
    pub(super) extra_vram_bytes: usize,
    pub(super) usable_extra_bytes: usize,
    pub(super) est_h2d_bytes_saved_per_visit: usize,
    pub(super) est_d2h_bytes_saved_per_visit: usize,
}

impl VramActPlan {
    pub(super) fn all_fcur_n_pinned(&self) -> bool {
        self.n_chunks > 0 && self.fcur_n_pinned == self.n_chunks
    }

    pub(super) fn any_fcur_n_pinned(&self) -> bool {
        self.fcur_n_pinned > 0
    }

    pub(super) fn cur_pinned_count(&self) -> usize {
        self.cur_pinned
    }

    pub(super) fn host_only(chunk_lens: &[usize], usable_extra_bytes: usize) -> Self {
        Self {
            tier: ActPinTier::HostOnly,
            n_chunks: chunk_lens.len(),
            total_tokens: chunk_lens.iter().copied().fold(0usize, usize::saturating_add),
            fcur_n_pinned: 0,
            cur_pinned: 0,
            borrowed_slots: 0,
            extra_fcur_n_slots: 0,
            extra_cur_slots: 0,
            extra_vram_bytes: 0,
            usable_extra_bytes,
            est_h2d_bytes_saved_per_visit: 0,
            est_d2h_bytes_saved_per_visit: 0,
        }
    }
}

/// Spare VRAM bytes safely usable above `max(configured_reserve, 1024 MiB) + margin`.
pub(super) fn usable_extra_vram_bytes(
    free_vram_bytes: usize,
    configured_reserve_bytes: usize,
    margin_bytes: usize,
) -> usize {
    let floor = configured_reserve_bytes
        .max(DESKTOP_VRAM_RESERVE_BYTES)
        .saturating_add(margin_bytes);
    free_vram_bytes.saturating_sub(floor)
}

/// Exact FP32 plane bytes for `tokens` activations (`tokens * 2304 * 4`).
pub(super) fn activation_plane_bytes(tokens: usize) -> usize {
    tokens.saturating_mul(MACRO_ACT_ROW_BYTES)
}

/// Plan VRAM residency for a macro-block's `fcur_n` (priority 1) and `cur`
/// (priority 2) FP32 planes without shrinking the expert cache or dipping
/// below `max(configured_reserve, 1024 MiB) + margin`.
pub(super) fn plan_vram_act_residency(
    chunk_lens: &[usize],
    chunk_c: usize,
    alt_slots_available: usize,
    free_vram_bytes: usize,
    configured_reserve_bytes: usize,
    margin_bytes: usize,
    enabled: bool,
) -> VramActPlan {
    let usable = usable_extra_vram_bytes(free_vram_bytes, configured_reserve_bytes, margin_bytes);
    let n_chunks = chunk_lens.len();
    if !enabled || n_chunks <= 2 || chunk_c == 0 || chunk_lens.contains(&0) {
        return VramActPlan::host_only(chunk_lens, usable);
    }
    if n_chunks > GATHER_FIELD_MAX || chunk_lens.iter().any(|&c| c > chunk_c || c > GATHER_FIELD_MAX) {
        return VramActPlan::host_only(chunk_lens, usable);
    }

    let mut alt_left = alt_slots_available;
    let mut extra_left = usable;
    let mut borrowed_slots = 0usize;
    let mut extra_fcur_n_slots = 0usize;
    let mut extra_cur_slots = 0usize;
    let mut extra_vram_bytes = 0usize;

    // Returns `Some(false)` when borrowed from `ch.alt`, `Some(true)` when
    // allocated from spare VRAM, or `None` when out of budget.
    let mut try_claim = |c: usize| -> Option<bool> {
        let need = activation_plane_bytes(c);
        if alt_left > 0 {
            alt_left -= 1;
            borrowed_slots += 1;
            Some(false)
        } else if extra_left >= need {
            extra_left -= need;
            extra_vram_bytes = extra_vram_bytes.saturating_add(need);
            Some(true)
        } else {
            None
        }
    };

    let mut fcur_n_pinned = 0usize;
    for &c in chunk_lens {
        match try_claim(c) {
            Some(used_extra) => {
                if used_extra {
                    extra_fcur_n_slots += 1;
                }
                fcur_n_pinned += 1;
            }
            None => break,
        }
    }

    let mut cur_pinned = 0usize;
    if fcur_n_pinned == n_chunks {
        for &c in chunk_lens {
            match try_claim(c) {
                Some(used_extra) => {
                    if used_extra {
                        extra_cur_slots += 1;
                    }
                    cur_pinned += 1;
                }
                None => break,
            }
        }
    }

    let tier = match (fcur_n_pinned, cur_pinned) {
        (0, _) => ActPinTier::HostOnly,
        (f, _) if f < n_chunks => ActPinTier::PartialFcurN,
        (_, 0) => ActPinTier::FullFcurN,
        (_, k) if k < n_chunks => ActPinTier::FullFcurNPartialCur,
        _ => ActPinTier::FullFcurNAndCur,
    };
    let total_tokens = chunk_lens.iter().copied().fold(0usize, usize::saturating_add);
    let fcur_n_tokens = chunk_lens[..fcur_n_pinned].iter().copied().fold(0usize, usize::saturating_add);
    let cur_tokens = chunk_lens[..cur_pinned].iter().copied().fold(0usize, usize::saturating_add);
    let est_h2d_bytes_saved_per_visit = activation_plane_bytes(fcur_n_tokens.saturating_mul(ROUTER_TOP_K))
        .saturating_add(activation_plane_bytes(cur_tokens));
    let est_d2h_bytes_saved_per_visit = activation_plane_bytes(fcur_n_tokens.saturating_add(cur_tokens));

    VramActPlan {
        tier,
        n_chunks,
        total_tokens,
        fcur_n_pinned,
        cur_pinned,
        borrowed_slots,
        extra_fcur_n_slots,
        extra_cur_slots,
        extra_vram_bytes,
        usable_extra_bytes: usable,
        est_h2d_bytes_saved_per_visit,
        est_d2h_bytes_saved_per_visit,
    }
}

/// Encode `(chunk, tok)` into a compact `u32` gather index `(chunk << 16) | tok`.
pub(super) fn pack_gather_idx(chunk: usize, tok: usize, chunk_lens: &[usize]) -> Result<u32, &'static str> {
    let &len = chunk_lens.get(chunk).ok_or("gather chunk index out of range")?;
    if tok >= len {
        return Err("gather token index out of range");
    }
    if chunk > GATHER_FIELD_MAX || tok > GATHER_FIELD_MAX {
        return Err("gather index exceeds u16 field");
    }
    let packed = (u32::try_from(chunk).map_err(|_| "chunk overflow")? << 16)
        | u32::try_from(tok).map_err(|_| "tok overflow")?;
    if packed == GATHER_SKIP_IDX {
        return Err("gather index collides with skip sentinel");
    }
    Ok(packed)
}

#[cfg(test)]
pub(super) fn unpack_gather_idx(packed: u32) -> Option<(usize, usize)> {
    (packed != GATHER_SKIP_IDX).then_some(((packed >> 16) as usize, (packed & 0xFFFF) as usize))
}

/// Pack `(chunk, tok)` pairs into a `u32` index table (`GATHER_SKIP_IDX` for
/// unpinned host chunks). Returns `(table, pinned_row_count)`.
pub(super) fn pack_gather_batch(
    pairs: &[(usize, usize)],
    chunk_lens: &[usize],
    fcur_n_pinned: usize,
) -> Result<(Vec<u32>, usize), &'static str> {
    let mut table = Vec::with_capacity(pairs.len());
    let mut pinned = 0usize;
    for &(chunk, tok) in pairs {
        let packed = pack_gather_idx(chunk, tok, chunk_lens)?;
        if chunk < fcur_n_pinned {
            table.push(packed);
            pinned += 1;
        } else {
            table.push(GATHER_SKIP_IDX);
        }
    }
    Ok((table, pinned))
}

pub(super) fn gather_table_bytes(n_chunks: usize, rows: usize) -> usize {
    n_chunks.saturating_mul(8).saturating_add(rows.saturating_mul(4))
}

pub(super) fn encode_gather_meta(src_planes: &[u64], idx: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(gather_table_bytes(src_planes.len(), idx.len()));
    for &p in src_planes {
        out.extend_from_slice(&p.to_le_bytes());
    }
    for &entry in idx {
        out.extend_from_slice(&entry.to_le_bytes());
    }
    out
}

pub(super) fn token_row_offset_bytes(tok: usize, chunk_len: usize) -> Result<usize, &'static str> {
    if tok >= chunk_len {
        return Err("token row offset out of chunk bounds");
    }
    tok.checked_mul(MACRO_ACT_ROW_BYTES).ok_or("token row offset overflow")
}

#[cfg(test)]
pub(super) fn ranges_overlap(a: (usize, usize), b: (usize, usize)) -> bool {
    a.0 < b.0.saturating_add(b.1) && b.0 < a.0.saturating_add(a.1)
}

#[cfg(test)]
pub(super) fn verify_non_overlapping(borrowed: &[(usize, usize)], protected: &[(usize, usize)]) -> bool {
    for (i, &a) in borrowed.iter().enumerate() {
        if a.1 == 0 {
            return false;
        }
        if borrowed[i + 1..].iter().any(|&b| ranges_overlap(a, b))
            || protected.iter().any(|&p| ranges_overlap(a, p))
        {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: usize = 1 << 20;

    fn uniform_chunks(n_tokens: usize, c: usize) -> Vec<usize> {
        let mut out = Vec::new();
        let mut rem = n_tokens;
        while rem > 0 {
            let take = rem.min(c);
            out.push(take);
            rem -= take;
        }
        out
    }

    #[test]
    fn disabled_and_two_chunk_blocks_stay_host_only() {
        let c4k = uniform_chunks(4096, 256);
        let off = plan_vram_act_residency(&c4k, 256, ALT_BORROW_SLOTS, 4096 * MIB, 1024 * MIB, 64 * MIB, false);
        assert_eq!((off.tier, off.borrowed_slots, off.extra_vram_bytes), (ActPinTier::HostOnly, 0, 0));
        let c2 = uniform_chunks(512, 256);
        let two = plan_vram_act_residency(&c2, 256, ALT_BORROW_SLOTS, 4096 * MIB, 1024 * MIB, 64 * MIB, true);
        assert_eq!((two.tier, two.borrowed_slots, two.extra_vram_bytes), (ActPinTier::HostOnly, 0, 0));
    }

    #[test]
    fn exact_2k_4k_8k_residency_and_desktop_reserve() {
        let (reserve, margin, plane_256) = (1024 * MIB, 64 * MIB, 256 * MACRO_ACT_ROW_BYTES);
        assert_eq!(plane_256, 2_359_296);

        let c2k = uniform_chunks(2048, 256);
        let p2k_zero = plan_vram_act_residency(&c2k, 256, ALT_BORROW_SLOTS, reserve, reserve, margin, true);
        assert_eq!(p2k_zero.tier, ActPinTier::FullFcurNPartialCur);
        assert_eq!((p2k_zero.fcur_n_pinned, p2k_zero.cur_pinned, p2k_zero.borrowed_slots, p2k_zero.extra_vram_bytes), (8, 5, 13, 0));
        assert!(p2k_zero.all_fcur_n_pinned());

        let p2k_full = plan_vram_act_residency(&c2k, 256, ALT_BORROW_SLOTS, reserve + margin + 3 * plane_256, reserve, margin, true);
        assert_eq!(p2k_full.tier, ActPinTier::FullFcurNAndCur);
        assert_eq!((p2k_full.fcur_n_pinned, p2k_full.cur_pinned, p2k_full.extra_vram_bytes), (8, 8, 3 * plane_256));

        let c4k = uniform_chunks(4096, 256);
        let p4k_zero = plan_vram_act_residency(&c4k, 256, ALT_BORROW_SLOTS, reserve, reserve, margin, true);
        assert_eq!((p4k_zero.tier, p4k_zero.fcur_n_pinned, p4k_zero.cur_pinned, p4k_zero.extra_vram_bytes), (ActPinTier::PartialFcurN, 13, 0, 0));
        assert_eq!(p4k_zero.est_h2d_bytes_saved_per_visit, 13 * 8 * plane_256);

        let p4k_fn = plan_vram_act_residency(&c4k, 256, ALT_BORROW_SLOTS, reserve + margin + 3 * plane_256, reserve, margin, true);
        assert_eq!((p4k_fn.tier, p4k_fn.fcur_n_pinned, p4k_fn.cur_pinned, p4k_fn.extra_vram_bytes), (ActPinTier::FullFcurN, 16, 0, 3 * plane_256));
        assert_eq!((p4k_fn.est_h2d_bytes_saved_per_visit, p4k_fn.est_d2h_bytes_saved_per_visit), (288 * MIB, 36 * MIB));

        let p4k_no_alt = plan_vram_act_residency(&c4k, 256, 0, reserve + margin + 36 * MIB - 1, reserve, margin, true);
        assert_eq!((p4k_no_alt.tier, p4k_no_alt.fcur_n_pinned), (ActPinTier::PartialFcurN, 15));
        assert!(p4k_no_alt.extra_vram_bytes <= p4k_no_alt.usable_extra_bytes);

        let p4k_both = plan_vram_act_residency(&c4k, 256, ALT_BORROW_SLOTS, reserve + margin + 19 * plane_256, reserve, margin, true);
        assert_eq!((p4k_both.tier, p4k_both.fcur_n_pinned, p4k_both.cur_pinned), (ActPinTier::FullFcurNAndCur, 16, 16));
        assert_eq!((p4k_both.est_h2d_bytes_saved_per_visit, p4k_both.est_d2h_bytes_saved_per_visit), (324 * MIB, 72 * MIB));

        let c8k = uniform_chunks(8192, 256);
        let p8k_fn = plan_vram_act_residency(&c8k, 256, ALT_BORROW_SLOTS, reserve + margin + 72 * MIB, reserve, margin, true);
        assert_eq!((p8k_fn.tier, p8k_fn.fcur_n_pinned, p8k_fn.cur_pinned, p8k_fn.extra_vram_bytes), (ActPinTier::FullFcurNPartialCur, 32, 13, 72 * MIB));
        let p8k_both = plan_vram_act_residency(&c8k, 256, ALT_BORROW_SLOTS, reserve + margin + 144 * MIB, reserve, margin, true);
        assert_eq!((p8k_both.tier, p8k_both.fcur_n_pinned, p8k_both.cur_pinned), (ActPinTier::FullFcurNAndCur, 32, 32));
        assert!(p8k_both.extra_vram_bytes <= p8k_both.usable_extra_bytes);
    }

    #[test]
    fn desktop_reserve_floor_blocks_lower_configured_reserve() {
        let c4k = uniform_chunks(4096, 256);
        let p = plan_vram_act_residency(&c4k, 256, 0, 1024 * MIB, 512 * MIB, 64 * MIB, true);
        assert_eq!((p.usable_extra_bytes, p.extra_vram_bytes, p.tier), (0, 0, ActPinTier::HostOnly));
        let p_hi = plan_vram_act_residency(&c4k, 256, 0, 1500 * MIB, 2048 * MIB, 64 * MIB, true);
        assert_eq!((p_hi.usable_extra_bytes, p_hi.tier), (0, ActPinTier::HostOnly));
    }

    #[test]
    fn partial_tail_chunk_and_index_packing_round_trip() {
        let lens = [256usize, 256, 37];
        let pairs = [(0, 0), (0, 255), (1, 17), (2, 0), (2, 36)];
        let (full_tab, pinned) = pack_gather_batch(&pairs, &lens, 3).expect("valid batch");
        assert_eq!(pinned, 5);
        for (&packed, &orig) in full_tab.iter().zip(&pairs) {
            assert_eq!(unpack_gather_idx(packed), Some(orig));
        }

        let (part_tab, pinned_part) = pack_gather_batch(&pairs, &lens, 2).expect("valid partial");
        assert_eq!((pinned_part, unpack_gather_idx(part_tab[2]), part_tab[3], part_tab[4]), (3, Some((1, 17)), GATHER_SKIP_IDX, GATHER_SKIP_IDX));
        assert!(pack_gather_idx(2, 37, &lens).is_err() && pack_gather_idx(3, 0, &lens).is_err());
        assert!(token_row_offset_bytes(37, 37).is_err());
        assert_eq!(token_row_offset_bytes(36, 37).expect("valid"), 36 * MACRO_ACT_ROW_BYTES);

        let bytes = encode_gather_meta(&[0x1000_u64, 0x2000, 0x3000], &full_tab);
        assert_eq!(bytes.len(), gather_table_bytes(3, 5));
        assert_eq!(u64::from_le_bytes(bytes[0..8].try_into().unwrap()), 0x1000);
        assert_eq!(u64::from_le_bytes(bytes[16..24].try_into().unwrap()), 0x3000);
        assert_eq!(u32::from_le_bytes(bytes[24..28].try_into().unwrap()), full_tab[0]);

        let tail_bytes = 37 * MACRO_ACT_ROW_BYTES;
        let p = plan_vram_act_residency(&lens, 256, 2, 1024 * MIB + 64 * MIB + tail_bytes, 1024 * MIB, 64 * MIB, true);
        assert_eq!((p.tier, p.borrowed_slots, p.extra_vram_bytes), (ActPinTier::FullFcurN, 2, tail_bytes));
    }

    #[test]
    fn non_overlap_and_4k_savings_invariants() {
        let alt = [(0x10_0000, 0x24_0000), (0x34_0000, 0x24_0000)];
        let live = [(0x58_0000, 0x24_0000), (0x7C_0000, 0x24_0000)];
        assert!(verify_non_overlapping(&alt, &live));
        assert!(!verify_non_overlapping(&alt, &[(0x50_0000, 0x24_0000)]));
        assert!(!verify_non_overlapping(&[(0x10_0000, 0x24_0000), (0x20_0000, 0x24_0000)], &live));
        assert!(!verify_non_overlapping(&[(0x10_0000, 0)], &live));

        let c4k = uniform_chunks(4096, 256);
        let plane = 256 * MACRO_ACT_ROW_BYTES;
        let p = plan_vram_act_residency(&c4k, 256, ALT_BORROW_SLOTS, 1024 * MIB + 64 * MIB + 19 * plane, 1024 * MIB, 64 * MIB, true);
        assert_eq!(48 * (p.est_h2d_bytes_saved_per_visit + p.est_d2h_bytes_saved_per_visit), 19_008 * MIB);
        assert_eq!(48 * 4096 * ROUTER_TOP_K * 4, 6 * MIB);
    }
}
