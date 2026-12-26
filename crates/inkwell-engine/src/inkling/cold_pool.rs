//! Persistent cold-SSD reader pool for Inkling's host-paged mode.
//!
//! Eliminates per-visit `std::thread::scope` OS thread spawns when reading
//! multiple cold experts in parallel from mmap into disjoint pinned staging slots.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;

use inkwell_core::{Error, Result};
use inkwell_st::{ModelDir, TensorEntry};

use crate::expert_fill::copy_expert_from_entries;

/// One cold expert read targeting a disjoint pre-reserved staging slice.
#[derive(Clone, Copy)]
pub(super) struct ColdJob {
    pub(super) md: *const ModelDir,
    pub(super) entries: *const [TensorEntry; 9],
    pub(super) offs: *const [usize; 9],
    pub(super) dst: *mut u8,
    pub(super) len: usize,
}

// SAFETY: jobs point to live `PagedHost`/`ExpertGeom` data and disjoint staging slots.
unsafe impl Send for ColdJob {}

struct ColdBatch {
    jobs: *const ColdJob,
    len: usize,
    next: *const AtomicUsize,
}

// SAFETY: `ColdJoin` drains all dispatched workers before `jobs` and `next` leave scope.
unsafe impl Send for ColdBatch {}

struct ColdWorker {
    tx: Option<mpsc::Sender<ColdBatch>>,
    done: mpsc::Receiver<Option<Error>>,
    handle: Option<std::thread::JoinHandle<()>>,
}

struct ColdJoin<'a> {
    workers: &'a [ColdWorker],
    count: usize,
    err: Option<Error>,
}

impl ColdJoin<'_> {
    fn drain(&mut self) -> Option<Error> {
        for w in &self.workers[..self.count] {
            if let Ok(Some(e)) = w.done.recv() {
                if self.err.is_none() {
                    self.err = Some(e);
                }
            }
        }
        self.count = 0;
        self.err.take()
    }
}

impl Drop for ColdJoin<'_> {
    fn drop(&mut self) {
        let _ = self.drain();
    }
}

/// Persistent worker pool reusing `n_workers` OS threads across decode visits.
pub(super) struct ColdReadPool(Vec<ColdWorker>);

impl Drop for ColdReadPool {
    fn drop(&mut self) {
        for w in &mut self.0 {
            w.tx.take();
            if let Some(h) = w.handle.take() {
                let _ = h.join();
            }
        }
    }
}

fn exec_cold_job(j: &ColdJob) -> Result<()> {
    // SAFETY: `j.md`, `j.entries`, `j.offs` live for the batch; `j.dst[..j.len]` is disjoint.
    unsafe {
        let (md, entries, offs) = (&*j.md, &*j.entries, &*j.offs);
        let slice = std::slice::from_raw_parts_mut(j.dst, j.len);
        #[cfg(target_os = "linux")]
        md.prefetch_tensors(entries.iter());
        copy_expert_from_entries(md, entries, offs, slice)
    }
}

impl ColdReadPool {
    /// Spawn up to `n_workers` persistent reader threads (falling back to fewer on error).
    pub(super) fn new(n_workers: usize) -> Self {
        let mut workers = Vec::with_capacity(n_workers);
        for _ in 0..n_workers {
            let (tx, rx) = mpsc::channel::<ColdBatch>();
            let (done_tx, done_rx) = mpsc::channel::<Option<Error>>();
            let Ok(handle) = std::thread::Builder::new().name("ink-cold".into()).spawn(move || {
                while let Ok(b) = rx.recv() {
                    let mut err = None;
                    // SAFETY: caller keeps `b.jobs[..b.len]` and `b.next` alive until `done_tx.send`.
                    unsafe {
                        loop {
                            let i = (*b.next).fetch_add(1, Ordering::Relaxed);
                            if i >= b.len {
                                break;
                            }
                            if let Err(e) = exec_cold_job(&*b.jobs.add(i)) {
                                if err.is_none() {
                                    err = Some(e);
                                }
                            }
                        }
                    }
                    if done_tx.send(err).is_err() {
                        break;
                    }
                }
            }) else {
                break;
            };
            workers.push(ColdWorker { tx: Some(tx), done: done_rx, handle: Some(handle) });
        }
        Self(workers)
    }

    /// Execute `jobs` inline when `len <= 1`, or work-steal across workers + caller.
    pub(super) fn run(&mut self, jobs: &[ColdJob]) -> Result<()> {
        if jobs.is_empty() {
            return Ok(());
        }
        if jobs.len() == 1 || self.0.is_empty() {
            let mut first = None;
            for j in jobs {
                if let Err(e) = exec_cold_job(j) {
                    if first.is_none() {
                        first = Some(e);
                    }
                }
            }
            return first.map_or(Ok(()), Err);
        }
        let next = AtomicUsize::new(0);
        let mut join = ColdJoin { workers: &self.0, count: 0, err: None };
        let dispatch = self.0.len().min(jobs.len() - 1);
        for w in &self.0[..dispatch] {
            let batch = ColdBatch { jobs: jobs.as_ptr(), len: jobs.len(), next: &raw const next };
            if w.tx.as_ref().is_some_and(|tx| tx.send(batch).is_ok()) {
                join.count += 1;
            }
        }
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= jobs.len() {
                break;
            }
            if let Err(e) = exec_cold_job(&jobs[i]) {
                if join.err.is_none() {
                    join.err = Some(e);
                }
            }
        }
        join.drain().map_or(Ok(()), Err)
    }
}
