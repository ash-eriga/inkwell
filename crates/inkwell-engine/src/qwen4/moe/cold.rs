use std::sync::mpsc;
use std::thread;

use inkwell_core::Error;
use inkwell_st::ModelDir;

use super::{ExpertGeom, ExpertSources, Result, fill_block};

/// Safetensors `(shard, file_offset)` key for ordering cold SSD reads
/// monotonically so SATA NCQ sweeps sequentially instead of randomly.
pub(super) fn expert_file_key(sources: &ExpertSources, layer: u32, expert: u32) -> (u32, u64) {
    sources
        .get(layer, expert)
        .iter()
        .map(|t| (t.shard, t.offset))
        .min()
        .unwrap_or((u32::MAX, u64::MAX))
}

/// Sort `(expert, slot)` cold misses in-place by safetensors `(shard, offset)`.
pub(super) fn sort_cold_by_offset(sources: &ExpertSources, layer: u32, cold: &mut [(u32, u32)]) {
    cold.sort_unstable_by_key(|&(expert, _)| expert_file_key(sources, layer, expert));
}

struct ColdJob {
    md: *const ModelDir,
    sources: *const ExpertSources,
    geom: *const ExpertGeom,
    layer: u32,
    expert: u32,
    dst: *mut u8,
    len: usize,
}

// SAFETY: `ColdPool::fill_wave` blocks on `PendingCold::drop` until every
// dispatched worker replies, so `md`, `sources`, `geom`, and each disjoint
// destination buffer remain live and unaliased for the duration of `run`.
unsafe impl Send for ColdJob {}

impl ColdJob {
    fn run(self) -> Result<bool> {
        // SAFETY: see the `Send` invariant above.
        unsafe {
            let md = &*self.md;
            let sources = &*self.sources;
            let geom = &*self.geom;
            let dst = std::slice::from_raw_parts_mut(self.dst, self.len);
            fill_block(md, sources, geom, self.layer, self.expert, dst)
        }
    }
}

#[derive(Debug)]
struct ColdWorker {
    dispatch: Option<mpsc::Sender<ColdJob>>,
    done: mpsc::Receiver<Result<bool>>,
    thread: Option<thread::JoinHandle<()>>,
}

impl Drop for ColdWorker {
    fn drop(&mut self) {
        self.dispatch.take();
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

/// Persistent worker pool for SSD-cold expert fills (mirrors `CopyPool` to
/// avoid spawning a `std::thread::scope` per 4-expert cold wave).
#[derive(Debug)]
pub(super) struct ColdPool(Vec<ColdWorker>);

struct PendingCold<'a> {
    workers: &'a [ColdWorker],
    indices: &'a mut [usize],
    count: usize,
    results: &'a mut [Result<bool>],
}

impl Drop for PendingCold<'_> {
    fn drop(&mut self) {
        for slot in 0..self.count {
            let idx = self.indices[slot];
            self.results[idx] = self.workers[slot]
                .done
                .recv()
                .unwrap_or_else(|_| Err(Error::Invalid("cold fill worker disconnected".into())));
        }
    }
}

impl ColdPool {
    /// Spawn `threads - 1` persistent background workers (the calling thread
    /// runs the first job in each wave, matching `CopyPool`).
    pub(super) fn new(threads: usize) -> std::io::Result<Self> {
        let mut workers = Vec::with_capacity(threads.saturating_sub(1));
        for i in 1..threads {
            let (dispatch, jobs) = mpsc::channel::<ColdJob>();
            let (completed, done) = mpsc::channel();
            let thread = thread::Builder::new()
                .name(format!("cold-fill-{i}"))
                .spawn(move || {
                    while let Ok(job) = jobs.recv() {
                        if completed.send(job.run()).is_err() {
                            break;
                        }
                    }
                })?;
            workers.push(ColdWorker {
                dispatch: Some(dispatch),
                done,
                thread: Some(thread),
            });
        }
        Ok(Self(workers))
    }

    /// Fill `blocks[i]` for `wave[i].0` (expert id) in parallel across the
    /// persistent workers, recording whether each expert hit checkpoint mmaps.
    #[expect(clippy::too_many_arguments, reason = "cold wave staging mirrors fill_block context")]
    pub(super) fn fill_wave(
        &mut self,
        md: &ModelDir,
        sources: &ExpertSources,
        geom: &ExpertGeom,
        layer: u32,
        wave: &[(u32, u32)],
        blocks: &mut [super::PinnedBlock],
        ssd_flags: &mut [bool],
    ) -> Result<()> {
        debug_assert_eq!(wave.len(), blocks.len());
        debug_assert_eq!(wave.len(), ssd_flags.len());
        let width = (self.0.len() + 1).max(1);
        for (sub_wave, (sub_blocks, sub_flags)) in wave
            .chunks(width)
            .zip(blocks.chunks_mut(width).zip(ssd_flags.chunks_mut(width)))
        {
            if sub_wave.len() <= 1 || self.0.is_empty() {
                for ((&(expert, _), block), flag) in
                    sub_wave.iter().zip(sub_blocks.iter_mut()).zip(sub_flags.iter_mut())
                {
                    *flag = fill_block(md, sources, geom, layer, expert, block.as_mut_slice())?;
                }
                continue;
            }
            let mut results: Vec<Result<bool>> = (0..sub_wave.len()).map(|_| Ok(false)).collect();
            let mut indices = vec![0usize; self.0.len()];
            {
                let (&(first_expert, _), rest_wave) =
                    sub_wave.split_first().expect("non-empty cold sub-wave");
                let (first_block, rest_blocks) =
                    sub_blocks.split_first_mut().expect("non-empty cold block slice");
                let mut pending = PendingCold {
                    workers: &self.0,
                    indices: &mut indices,
                    count: 0,
                    results: &mut results,
                };
                for (offset, (&(expert, _), block)) in
                    rest_wave.iter().zip(rest_blocks.iter_mut()).enumerate()
                {
                    let idx = offset + 1;
                    let dst = block.as_mut_slice();
                    if let Some(worker) = pending.workers.get(pending.count) {
                        let job = ColdJob {
                            md: std::ptr::from_ref(md),
                            sources: std::ptr::from_ref(sources),
                            geom: std::ptr::from_ref(geom),
                            layer,
                            expert,
                            dst: dst.as_mut_ptr(),
                            len: dst.len(),
                        };
                        if worker
                            .dispatch
                            .as_ref()
                            .expect("live cold worker")
                            .send(job)
                            .is_ok()
                        {
                            pending.indices[pending.count] = idx;
                            pending.count += 1;
                            continue;
                        }
                    }
                    pending.results[idx] = fill_block(md, sources, geom, layer, expert, dst);
                }
                pending.results[0] =
                    fill_block(md, sources, geom, layer, first_expert, first_block.as_mut_slice());
            }
            let mut err = None;
            for (flag, res) in sub_flags.iter_mut().zip(results) {
                match res {
                    Ok(did_ssd) => *flag = did_ssd,
                    Err(e) if err.is_none() => err = Some(e),
                    Err(_) => {}
                }
            }
            if let Some(e) = err {
                return Err(e);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use inkwell_st::{StDType, TensorEntry};

    fn make_entry(shard: u32, offset: u64) -> TensorEntry {
        TensorEntry {
            name: "p".into(),
            dtype: StDType::U8,
            shape: vec![1],
            offset,
            len: 1,
            shard,
        }
    }

    fn make_sources(locations: &[(u32, u64)]) -> ExpertSources {
        let pieces = locations
            .iter()
            .map(|&(shard, offset)| {
                std::array::from_fn(|i| {
                    // Put the earliest offset at a non-zero piece index to prove
                    // the sort scans all nine tensors, not only piece 0.
                    let off = if i == 2 { offset } else { offset + 100 + i as u64 };
                    make_entry(shard, off)
                })
            })
            .collect();
        ExpertSources::from_pieces_for_test(pieces, locations.len())
    }

    #[test]
    fn cold_misses_sort_monotonically_by_shard_and_file_offset() {
        let sources = make_sources(&[
            (2, 500),
            (0, 900),
            (1, 200),
            (0, 100),
            (1, 200),
            (0, 300),
        ]);
        let mut cold = vec![(0, 10), (1, 11), (2, 12), (3, 13), (4, 14), (5, 15)];
        sort_cold_by_offset(&sources, 0, &mut cold);
        let keys: Vec<_> = cold.iter().map(|&(e, _)| expert_file_key(&sources, 0, e)).collect();
        assert_eq!(
            keys,
            vec![(0, 100), (0, 300), (0, 900), (1, 200), (1, 200), (2, 500)]
        );
        // Slot ownership stays bound to each expert id.
        assert_eq!(cold[0], (3, 13));
        assert_eq!(cold[1], (5, 15));
        assert_eq!(cold[2], (1, 11));
        assert_eq!(cold[5], (0, 10));
    }
}
