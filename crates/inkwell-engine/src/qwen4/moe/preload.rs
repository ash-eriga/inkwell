//! Startup preload of the routed experts into `SmartMemory`.

use std::ops::Range;

use super::host::{ExpertKey, MIB, PIECES};
use super::{fill_block, host_reserve, mem_available, ExpertSources, ModelDir, Result, TensorEntry, Weights};
use crate::qwen4::weights::nlen;
use crate::smart_mem::preload::{should_drop_page_cache, with_ordered_reads, CacheRelease, READ_AHEAD};
use crate::smart_mem::{Sample, SmartMemory};

/// Bytes per readahead request. Linux truncates a larger request to the
/// device's readahead window, which defaults to 128 KiB.
const READAHEAD_BYTES: usize = 128 * 1024;

/// Whether copied checkpoint pages must leave the page cache right now, with
/// `remaining` expert bytes still to be loaded into host RAM.
pub(in crate::qwen4) fn drops_page_cache(remaining: usize) -> Result<bool> {
    Ok(should_drop_page_cache(mem_available(), host_reserve()?, remaining))
}

/// Start reading one expert's pieces into the page cache.
fn read_ahead(md: &ModelDir, pieces: &[TensorEntry; PIECES]) {
    for piece in pieces {
        for off in (0..nlen(piece.len)).step_by(READAHEAD_BYTES) {
            // Only a hint: the read itself reports a bad range.
            let _ = md.advise_willneed_offset(piece, off, READAHEAD_BYTES);
        }
    }
}

impl ExpertSources {
    fn key(&self, index: usize) -> ExpertKey {
        (
            u32::try_from(index / self.n_expert).expect("layer index"),
            u32::try_from(index % self.n_expert).expect("expert index"),
        )
    }

    /// Slot bytes of the experts the host RAM cache does not hold (yet).
    pub(in crate::qwen4) fn unloaded_bytes(&self, slot_bytes: usize) -> usize {
        let resident = self.smart.as_ref()
            .map_or(0, |cache| cache.lock().expect("smart cache poisoned").resident());
        self.pieces.len().saturating_sub(resident).saturating_mul(slot_bytes)
    }

    fn drop_cached(&self, md: &ModelDir, experts: Range<usize>) {
        md.advise_dontneed_tensors(self.pieces[experts].iter().flatten());
    }

    /// Copy experts into `cache` in `(layer, expert)` order until it has no
    /// headroom left. `value` is the host RAM setting.
    ///
    /// Only this thread samples memory and admits. The readers copy images out
    /// of the mmaps, each asking the kernel for the same expert one layer on.
    pub(super) fn preload_smart(&self, w: &Weights, cache: &mut SmartMemory, value: &str) -> Result<()> {
        let start = std::time::Instant::now();
        let total = self.pieces.len();
        let slot = w.pager_layout().slot_bytes();
        let n_layers = (total / self.n_expert).max(1);
        // Spread the pinned slots evenly across the layers.
        let direct_cap = cache.direct_cap();
        let pin_per_layer = direct_cap / n_layers;
        let extra_pins = direct_cap % n_layers;
        let (md, geoms) = (&w.dir, &w.expert_geom);
        let mut release = CacheRelease::new(host_reserve()?, slot, total);

        let loaded = with_ordered_reads(total, slot, |i, image| {
            if let Some(pieces) = self.pieces.get(i + self.n_expert) {
                read_ahead(md, pieces);
            }
            let (layer, expert) = self.key(i);
            image.fill(0);
            fill_block(md, self, &geoms[layer as usize], layer, expert, image)?;
            Ok(())
        }, |images| {
            for i in 0..total {
                cache.sample(Sample::Throttled);
                if value == "all" && !cache.can_preload() {
                    cache.sample(Sample::Immediate);
                }
                if !cache.can_preload() {
                    return Ok(i);
                }
                let (layer, expert) = self.key(i);
                if expert == 0 {
                    self.drop_cached(md, release.due(i, mem_available()));
                }
                let pin_limit = pin_per_layer + usize::from((layer as usize) < extra_pins);
                let admitted = images.next_image(|image| {
                    if (expert as usize) < pin_limit {
                        cache.admit((layer, expert), image)
                    } else {
                        cache.admit_slab_only((layer, expert), image)
                    }
                })?;
                debug_assert!(admitted, "preload headroom admits every new expert");
            }
            Ok(total)
        })?;

        let mut due = release.due(loaded, mem_available());
        if release.dropping() && loaded < total {
            // Also return what was read ahead but never admitted.
            due.end = (loaded + self.n_expert + READ_AHEAD).min(total);
        }
        self.drop_cached(md, due);
        if inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.qwen4().telemetry_policy.memdbg) {
            eprintln!("host_ram_preload: slots={loaded}/{total} mib={} page_cache={} elapsed={:.2}s",
                loaded * slot / MIB, if release.dropping() { "dropped" } else { "kept" },
                start.elapsed().as_secs_f64());
        }
        Ok(())
    }
}
