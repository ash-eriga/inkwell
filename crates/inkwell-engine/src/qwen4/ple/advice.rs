//! Paging advice for the Engram table: page-span coalescing, and the policy
//! that keeps read pages mapped while host RAM is plentiful.

use std::time::{Duration, Instant};

use inkwell_core::runtime_config::RuntimeConfig;
use inkwell_core::Result;

use super::super::moe::mem_available;
use super::super::weights::Weights;
use super::ROW_BYTES;

/// Coalescing granule. The kernel rounds advice to its real page size, so on
/// larger pages this only merges less; it never covers the wrong bytes.
pub(super) const PAGE: usize = 4096;
/// Spare RAM above the host reserve that makes dropping pages pointless.
pub(super) const KEEP_HEADROOM: usize = 2 << 30;
/// `/proc/meminfo` is read at most once per interval, never per token.
const RESAMPLE: Duration = Duration::from_millis(500);

/// Pages of one table tensor: `(tensor id, start, end)` in tensor bytes.
pub(super) type Span = (u32, usize, usize);

/// What happens to table pages once their rows are copied out.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Retention {
    #[default]
    Drop,
    Keep,
}

/// Keep pages only with `KEEP_HEADROOM` to spare above the reserve. An
/// unreadable `MemAvailable` arrives as zero and drops.
pub(super) fn retention(available: usize, reserve: usize) -> Retention {
    match available.checked_sub(reserve) {
        Some(spare) if spare >= KEEP_HEADROOM => Retention::Keep,
        _ => Retention::Drop,
    }
}

/// The throttled [`Retention`] decision.
#[derive(Debug, Default)]
pub(super) struct Residency {
    sampled: Option<Instant>,
    current: Retention,
}

impl Residency {
    /// The current decision, resampling `MemAvailable` when it is stale. When
    /// RAM turns tight, the pages kept so far are released in one sweep.
    pub(super) fn refresh(&mut self, w: &Weights) -> Result<Retention> {
        if self.sampled.is_some_and(|at| at.elapsed() < RESAMPLE) {
            return Ok(self.current);
        }
        let reserve = RuntimeConfig::global()?
            .resources()
            .host_ram_reserve_mib
            .saturating_mul(1 << 20);
        let next = retention(mem_available(), reserve);
        if (self.current, next) == (Retention::Keep, Retention::Drop) {
            for &id in w.dir.ngram.iter().flat_map(|ng| &ng.shards) {
                let _ = w.dir.drop_tensor_pages(&w.dir.tensors()[id as usize]);
            }
        }
        self.sampled = Some(Instant::now());
        self.current = next;
        Ok(next)
    }
}

/// The pages holding bytes `at..at + len` of a tensor of `limit` bytes that
/// starts `phase` bytes into a page, clamped to the tensor.
pub(super) fn page_span(phase: usize, limit: usize, at: usize, len: usize) -> Option<(usize, usize)> {
    if len == 0 || at >= limit {
        return None;
    }
    let end = at.saturating_add(len).min(limit);
    let first = phase.checked_add(at)? / PAGE * PAGE;
    let last = phase.checked_add(end)?.checked_next_multiple_of(PAGE)?;
    Some((first.saturating_sub(phase), (last - phase).min(limit)))
}

/// Sort spans and merge the overlapping or adjacent ones of each tensor.
pub(super) fn coalesce(mut spans: Vec<Span>) -> Vec<Span> {
    spans.sort_unstable();
    spans.dedup_by(|next, kept| {
        let touching = next.0 == kept.0 && next.1 <= kept.2;
        if touching {
            kept.2 = kept.2.max(next.2);
        }
        touching
    });
    spans
}

/// Minimal page spans covering the `(tensor id, byte offset)` table rows.
/// Rows outside their tensor are skipped here; reading them is the error.
pub(super) fn row_spans(w: &Weights, rows: impl IntoIterator<Item = (u32, usize)>) -> Vec<Span> {
    let spans = rows
        .into_iter()
        .filter_map(|(id, at)| {
            // Mappings start on a page, so the address gives the file phase.
            let data = w.dir.data(&w.dir.tensors()[id as usize]).ok()?;
            let phase = data.as_ptr().addr() % PAGE;
            let (start, end) = page_span(phase, data.len(), at, ROW_BYTES)?;
            Some((id, start, end))
        })
        .collect();
    coalesce(spans)
}

/// Start readahead (`MADV_WILLNEED`), one call per span.
pub(super) fn will_need(w: &Weights, spans: &[Span]) {
    for &(id, start, end) in spans {
        let _ = w.dir.advise_willneed_offset(&w.dir.tensors()[id as usize], start, end - start);
    }
}

/// Unmap the pages (`MADV_DONTNEED`), one call per span.
pub(super) fn dont_need(w: &Weights, spans: &[Span]) {
    for &(id, start, end) in spans {
        let _ = w.dir.advise_dontneed_offset(&w.dir.tensors()[id as usize], start, end - start);
    }
}
