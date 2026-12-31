//! Row mapping of the bounded Inkling sliding-window KV arenas.
//!
//! An arena of `cap` rows holds absolute position `pos` at row
//! `pos - swa_base`. When an append would run past the end, the newest
//! [`KEEP_ROWS`] rows move to the front and `swa_base` advances. The base stays
//! a multiple of [`ROW_ALIGN`]: the chunked attention kernel reads K/V in
//! 32-row tiles aligned to row 0, so an aligned base keeps the tile boundaries,
//! and therefore the float reduction order, of the unbounded layout.
//!
//! Pure arithmetic, built without CUDA so the CPU gate covers it.

/// K/V tile height of the chunked attention kernel.
const ROW_ALIGN: usize = 32;
/// Longest single append: one prefill chunk.
const MAX_APPEND_ROWS: usize = 256;
/// Arena rows in bounded mode.
const BOUNDED_ROWS: usize = 2432;
/// Rows kept by a compaction or a prefix checkpoint: the 1024-row window plus
/// one alignment tile.
pub(crate) const KEEP_ROWS: usize = 1056;

const _: () = assert!(KEEP_ROWS.is_multiple_of(ROW_ALIGN) && BOUNDED_ROWS.is_multiple_of(ROW_ALIGN));
// Source and destination of a compaction never overlap.
const _: () = assert!(2 * KEEP_ROWS + MAX_APPEND_ROWS <= BOUNDED_ROWS);

/// Arena rows for a session of `max_ctx` tokens in bounded mode.
#[cfg(test)]
pub(crate) fn bounded_capacity(max_ctx: usize) -> usize {
    max_ctx.min(BOUNDED_ROWS)
}

/// First row of the aligned [`KEEP_ROWS`]-row tail of an arena holding `rows`
/// rows. The tail covers every row a later token can still attend to.
#[cfg(test)]
pub(crate) fn tail_start(rows: usize) -> usize {
    rows.next_multiple_of(ROW_ALIGN).saturating_sub(KEEP_ROWS)
}

/// Rows to shift out before appending `n_append` rows at `row`: `Some(0)` when
/// they already fit, `None` when a non-overlapping compaction cannot help.
#[cfg(test)]
pub(crate) fn append_shift(row: usize, n_append: usize, cap: usize) -> Option<usize> {
    if row + n_append <= cap {
        return Some(0);
    }
    let shift = tail_start(row);
    (shift >= KEEP_ROWS && row - shift + n_append <= cap).then_some(shift)
}

/// Whether `missing` more bytes can be pinned while leaving `reserve` free.
#[cfg(test)]
pub(crate) fn host_ram_fits(missing: usize, available: usize, reserve: usize) -> bool {
    available >= reserve.saturating_add(missing)
}

#[cfg(test)]
mod tests {
    use super::*;

    const WINDOW: usize = 1024;
    const POISON: usize = usize::MAX;

    /// Bounded arena whose rows hold the absolute position written to them.
    struct Arena {
        rows: Vec<usize>,
        swa_base: usize,
    }

    impl Arena {
        fn append(&mut self, pos: usize, n: usize) -> bool {
            let shift = append_shift(pos - self.swa_base, n, self.rows.len()).expect("append fits");
            if shift > 0 {
                assert!(shift >= KEEP_ROWS, "source and destination overlap");
                self.rows.copy_within(shift..shift + KEEP_ROWS, 0);
                self.rows[KEEP_ROWS..].fill(POISON);
                self.swa_base += shift;
            }
            for p in pos..pos + n {
                self.rows[p - self.swa_base] = p;
            }
            shift > 0
        }

        /// Save the tail at `pos`, wipe the arena, and restore it at row 0.
        fn checkpoint_roundtrip(&mut self, pos: usize) {
            let start = tail_start(pos - self.swa_base);
            let saved = self.rows[start..start + KEEP_ROWS].to_vec();
            self.rows.fill(POISON);
            self.rows[..KEEP_ROWS].copy_from_slice(&saved);
            self.swa_base += start;
        }
    }

    #[test]
    fn bounded_rows_match_an_unbounded_buffer_over_10k_appends() {
        let mut arena = Arena { rows: vec![POISON; bounded_capacity(1 << 20)], swa_base: 0 };
        let mut full: Vec<usize> = Vec::new();
        let (mut seed, mut compactions) = (1usize, 0usize);
        let mut hit_sizes = [false; MAX_APPEND_ROWS + 1];
        for step in 0..10_000usize {
            seed = (seed * 1_103_515_245 + 12_345) % (1 << 31);
            // Mix decode steps, full chunks and arbitrary partial chunks.
            let n = match step % 8 {
                0 => 1,
                1 => MAX_APPEND_ROWS,
                _ => (seed >> 8) % MAX_APPEND_ROWS + 1,
            };
            hit_sizes[n] = true;
            let pos = full.len();
            if step % 97 == 96 {
                arena.checkpoint_roundtrip(pos);
            }
            compactions += usize::from(arena.append(pos, n));
            full.extend(pos..pos + n);

            assert_eq!(arena.swa_base % ROW_ALIGN, 0);
            assert!(full.len() - arena.swa_base <= arena.rows.len());
            // Every row any token of this append reads, from the kernel's
            // aligned tile start, equals the unbounded buffer's row.
            let row = pos - arena.swa_base;
            let first = (pos + 1).saturating_sub(WINDOW) / ROW_ALIGN * ROW_ALIGN;
            let first_row = (row + 1).saturating_sub(WINDOW) / ROW_ALIGN * ROW_ALIGN;
            assert_eq!(first_row + arena.swa_base, first);
            assert_eq!(arena.rows[first_row..row + n], full[first..]);
        }
        assert!(hit_sizes[1..].iter().all(|&hit| hit), "every chunk size is exercised");
        assert!(compactions > 100);
    }

    #[test]
    fn appends_that_fit_never_move_rows() {
        // Default mode: the arena spans the whole context.
        assert_eq!(append_shift(65_535, 1, 65_536), Some(0));
        assert_eq!(append_shift(65_408, 128, 65_536), Some(0));
        // Short bounded contexts end before a compaction is possible.
        assert_eq!(bounded_capacity(2000), 2000);
        assert_eq!(append_shift(1999, 1, 2000), Some(0));
        assert_eq!(append_shift(2000, 1, 2000), None);
    }

    #[test]
    fn compaction_is_aligned_disjoint_and_in_bounds() {
        for row in BOUNDED_ROWS - MAX_APPEND_ROWS + 1..=BOUNDED_ROWS {
            let shift = append_shift(row, MAX_APPEND_ROWS, BOUNDED_ROWS).expect("compaction");
            assert_eq!(shift % ROW_ALIGN, 0);
            assert!(shift >= KEEP_ROWS && shift + KEEP_ROWS <= BOUNDED_ROWS);
            assert!(row - shift >= WINDOW);
        }
    }

    #[test]
    fn checkpoint_needs_spare_host_ram() {
        assert!(host_ram_fits(165, 3237, 3072));
        assert!(!host_ram_fits(165, 3236, 3072));
        assert!(host_ram_fits(0, 3072, 3072));
        assert!(!host_ram_fits(1, usize::MAX - 1, usize::MAX));
    }
}
