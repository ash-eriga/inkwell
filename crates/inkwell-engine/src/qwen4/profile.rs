//! Stage timers for the P3-Perf profile pass (`INKWELL_Q4_PROFILE=1`).
//!
//! Marks are laps: each [`mark`] charges the time since the previous mark to
//! a named stage, after syncing the compute stream when profiling is on. The
//! sync makes every stage's wall time host-visible (the pipeline gaps each
//! stage hides show up inside the stage, not as noise elsewhere), so a
//! profiled run's token rate is a lower bound on the unprofiled rate. Off
//! (the default), a mark is one atomic bool load and no sync.

use std::cell::RefCell;
use std::time::Instant;

use inkwell_core::Result;
use inkwell_cuda::stream::CudaStream;

thread_local! {
    static PROF: RefCell<Prof> = RefCell::new(Prof::default());
}

#[derive(Default)]
struct Prof {
    on: bool,
    last: Option<Instant>,
    /// `(stage, us, calls)`
    stages: Vec<(&'static str, u64, u64)>,
    /// `(event, hits)`
    counts: Vec<(&'static str, u64)>,
    /// wall clock of the profiled span (set at [`start`])
    span: Option<Instant>,
    /// tokens generated over the span (for per-token columns)
    tokens: u64,
}

/// Profiling on for this process?
#[must_use]
pub fn on() -> bool {
    PROF.with_borrow(|p| p.on)
}

/// Reset and arm the profiler when `INKWELL_Q4_PROFILE` is set.
pub fn start() {
    PROF.with_borrow_mut(|p| {
        p.on = std::env::var("INKWELL_Q4_PROFILE").is_ok();
        p.stages.clear();
        p.counts.clear();
        p.last = Some(Instant::now());
        p.span = Some(Instant::now());
        p.tokens = 0;
    });
}

/// Charge the time since the previous mark to `stage` (syncing `s` first
/// when profiling is on).
///
/// # Errors
/// The stream sync's failure.
pub fn mark(stage: &'static str, s: &CudaStream) -> Result<()> {
    let now = Instant::now();
    PROF.with_borrow_mut(|p| {
        if !p.on {
            return Ok(());
        }
        s.synchronize()?;
        let last = p.last.replace(now).unwrap_or(now);
        let us = u64::try_from((now - last).as_micros()).unwrap_or(u64::MAX);
        match p.stages.iter_mut().find(|(n, _, _)| *n == stage) {
            Some((_, acc, calls)) => {
                *acc += us;
                *calls += 1;
            }
            None => p.stages.push((stage, us, 1)),
        }
        Ok(())
    })
}

/// Count event hits (acceptance positions, drafts, fills, ...).
pub fn count(event: &'static str, hits: u64) {
    PROF.with_borrow_mut(|p| {
        if !p.on {
            return;
        }
        match p.counts.iter_mut().find(|(n, _)| *n == event) {
            Some((_, c)) => *c += hits,
            None => p.counts.push((event, hits)),
        }
    });
}

/// Record `n` generated tokens (the per-token divisor in [`dump`]).
pub fn tokens(n: u64) {
    PROF.with_borrow_mut(|p| p.tokens += n);
}

/// Print the stage table to stderr: total, per-token, share, calls.
pub fn dump() {
    PROF.with_borrow(|p| {
        if !p.on {
            return;
        }
        let span_us = p.span.map_or(0, |t| u64::try_from((Instant::now() - t).as_micros()).unwrap_or(0));
        let per_tok = p.tokens.max(1);
        let total: u64 = p.stages.iter().map(|(_, us, _)| us).sum();
        eprintln!("---- stage profile ({} tokens, span {:.1} ms) ----", p.tokens, f64::from(u32::try_from(span_us / 1000).unwrap_or(0)));
        let mut stages = p.stages.clone();
        stages.sort_unstable_by(|a, b| b.1.cmp(&a.1));
        for (name, us, calls) in stages {
            eprintln!(
                "{name:<14} {us:>9} us  {:>7.2} ms/tok  {:>5.1}%  {calls:>6} calls",
                us as f64 / 1000.0 / per_tok as f64,
                us as f64 * 100.0 / total.max(1) as f64,
            );
        }
        eprintln!("---- counts ----");
        for (name, hits) in &p.counts {
            eprintln!("{name:<24} {hits}");
        }
    });
}
