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
use inkwell_cuda::stream::{CudaEvent, CudaStream};

thread_local! {
    static PROF: RefCell<Prof> = RefCell::new(Prof::default());
}

#[derive(Default)]
struct Prof {
    on: bool,
    last: Option<Instant>,
    /// `(stage, us, calls)`, kept sorted by stage for lookup
    stages: Vec<(&'static str, u64, u64)>,
    /// `(event, hits)`, kept sorted by event for lookup
    counts: Vec<(&'static str, u64)>,
    /// wall clock of the profiled span (set at [`start`])
    span: Option<Instant>,
    /// tokens generated over the span (for per-token columns)
    tokens: u64,
    /// whether the active pass records compute-stream timestamps
    events_on: bool,
    /// stage label per recorded event; its length is the active cursor into `event_pool`
    event_labels: Vec<&'static str>,
    /// timed events reused across marks and passes
    event_pool: Vec<CudaEvent>,
    prefill: bool,
}

/// Profiling on for this process?
#[must_use]
pub fn on() -> bool {
    PROF.with_borrow(|p| p.on)
}

/// Reset and arm the profiler when `INKWELL_Q4_PROFILE` is set.
pub fn start() {
    PROF.with_borrow_mut(|p| {
        p.on = inkwell_core::runtime_config::startup_var("INKWELL_Q4_PROFILE").is_ok();
        p.stages.clear();
        p.counts.clear();
        p.last = Some(Instant::now());
        p.span = Some(Instant::now());
        p.tokens = 0;
        p.events_on = false;
        p.event_labels.clear();
        p.stages.reserve(32);
        p.counts.reserve(32);
        p.event_labels.reserve(256);
        p.event_pool.reserve(256);
    });
}

/// Enable compute-stream timestamp collection for the current benchmark pass.
///
/// # Errors
/// Returns an error if startup configuration is invalid.
#[expect(clippy::fn_params_excessive_bools, reason = "selects the prefill or decode profiling policy")]
pub fn start_events(prefill: bool) -> Result<()> {
    let policy = inkwell_core::runtime_config::RuntimeConfig::global()?.qwen4().telemetry_policy;
    let enabled = if prefill { policy.prefill_events } else { policy.decode_events };
    PROF.with_borrow_mut(|p| -> Result<()> {
        // A previous pass's last event bounds every earlier recorded event.
        if let Some(index) = p.event_labels.len().checked_sub(1) {
            p.event_pool[index].synchronize()?;
        }
        p.events_on = enabled;
        p.event_labels.clear();
        p.prefill = prefill;
        Ok(())
    })
}

fn dump_recorded(p: &Prof) -> Result<()> {
    let count = p.event_labels.len();
    if count == 0 { return Ok(()); }
    p.event_pool[count - 1].synchronize()?;
    let mut totals = std::collections::BTreeMap::new();
    for i in 1..count {
        let stage = p.event_labels[i];
        let ms = inkwell_cuda::sys::event_elapsed_ms(
            p.event_pool[i - 1].raw(),
            p.event_pool[i].raw(),
        )?;
        let (total, calls) = totals.entry(stage).or_insert((0.0, 0));
        *total += f64::from(ms);
        *calls += 1;
    }
    for (stage, (ms, calls)) in totals {
        eprintln!("stream_events {stage} ms={ms:.3} calls={calls}");
    }
    Ok(())
}

/// Resolve timestamps after the pass, synchronizing only its final marker.
///
/// # Errors
/// Returns a CUDA error if synchronization or timestamp resolution fails.
pub fn dump_events() -> Result<()> {
    PROF.with_borrow_mut(|p| {
        p.events_on = false;
        let outcome = dump_recorded(p);
        p.event_labels.clear();
        outcome
    })
}

/// Charge the time since the previous mark to `stage` (syncing `s` first
/// when profiling is on).
///
/// # Errors
/// The stream sync's failure.
pub fn mark(stage: &'static str, s: &CudaStream) -> Result<()> {
    PROF.with_borrow_mut(|p| {
        let label = if p.prefill {
            match stage {
                "hc_mix" | "hc_post" => "dense_proj",
                "moe_chain" | "moe_hits" | "moe_gu" | "ffn" | "moe_shared" => "moe_compute",
                "moe_ids_d2h" | "moe_pager" | "moe_fill" => "moe_supply",
                other => other,
            }
        } else {
            stage
        };
        record_event(p, label, s)?;
        if !p.on {
            return Ok(());
        }
        s.synchronize()?;
        let now = Instant::now();
        let last = p.last.replace(now).unwrap_or(now);
        let us = u64::try_from((now - last).as_micros()).unwrap_or(u64::MAX);
        match p.stages.binary_search_by_key(&stage, |&(name, _, _)| name) {
            Ok(index) => {
                let (_, acc, calls) = &mut p.stages[index];
                *acc += us;
                *calls += 1;
            }
            Err(index) => p.stages.insert(index, (stage, us, 1)),
        }
        Ok(())
    })
}

fn record_event(p: &mut Prof, stage: &'static str, s: &CudaStream) -> Result<()> {
    if !p.events_on { return Ok(()); }
    let index = p.event_labels.len();
    if index == p.event_pool.len() {
        p.event_pool.push(CudaEvent::timing()?);
    }
    p.event_pool[index].record(s)?;
    p.event_labels.push(stage);
    Ok(())
}

pub(super) fn prefill_event(stage: &'static str, s: &CudaStream) -> Result<()> {
    PROF.with_borrow_mut(|p| {
        if p.prefill { record_event(p, stage, s) } else { Ok(()) }
    })
}

/// Count event hits (acceptance positions, drafts, fills, ...).
pub fn count(event: &'static str, hits: u64) {
    PROF.with_borrow_mut(|p| {
        if !p.on {
            return;
        }
        match p.counts.binary_search_by_key(&event, |&(name, _)| name) {
            Ok(index) => p.counts[index].1 += hits,
            Err(index) => p.counts.insert(index, (event, hits)),
        }
    });
}

/// Record `n` generated tokens (the per-token divisor in [`dump`]).
pub fn tokens(n: u64) {
    PROF.with_borrow_mut(|p| p.tokens += n);
}

#[expect(
    clippy::cast_precision_loss,
    reason = "display-only microsecond counts, far under f64's 2^53"
)]
fn as_f64(v: u64) -> f64 {
    v as f64
}

/// Print the stage table to stderr: total, per-token, share, calls.
pub fn dump() {
    PROF.with_borrow(|p| {
        if !p.on {
            return;
        }
        let span_ms = p
            .span
            .map_or(0.0f64, |t| t.elapsed().as_secs_f64() * 1000.0);
        let per_tok = p.tokens.max(1);
        let total: u64 = p.stages.iter().map(|(_, us, _)| us).sum();
        let span = span_ms;
        eprintln!("---- stage profile ({} tokens, span {span:.1} ms) ----", p.tokens);
        let mut stages = p.stages.clone();
        stages.sort_unstable_by_key(|&(_, us, _)| std::cmp::Reverse(us));
        for (name, us, calls) in stages {
            eprintln!(
                "{name:<14} {us:>9} us  {:>7.2} ms/tok  {:>5.1}%  {calls:>6} calls",
                as_f64(us) / 1000.0 / as_f64(per_tok),
                as_f64(us) * 100.0 / as_f64(total.max(1)),
            );
        }
        eprintln!("---- counts ----");
        for (name, hits) in &p.counts {
            eprintln!("{name:<24} {hits}");
        }
    });
}

#[test]
fn counter_lookup_sorts_and_accumulates() {
    PROF.with_borrow_mut(|p| {
        p.on = true;
        p.counts.clear();
    });
    count("zeta", 1);
    count("alpha", 2);
    count("zeta", 3);
    PROF.with_borrow_mut(|p| {
        assert_eq!(p.counts, vec![("alpha", 2u64), ("zeta", 4u64)]);
        p.on = false;
    });
}
