//! Cached-step host timing collection (`INKWELL_STEPPROF`).

/// One cached-step host timing row, microseconds.
#[derive(Default, Debug, Clone, Copy)]
pub(super) struct StepProfRow {
    pub(super) marshal: u64,
    pub(super) embd: u64,
    pub(super) h2d: u64,
    pub(super) prefetch: u64,
    pub(super) sched: u64,
    pub(super) tailq: u64,
    pub(super) premarshal: u64,
    pub(super) wait: u64,
    pub(super) total: u64,
}

/// Retained `INKWELL_STEPPROF` rows. One row is 9 `u64`, so the cap bounds the
/// table at ~4.5 MiB: a long profiling run must not grow it without limit.
pub(super) const STEP_PROF_MAX_ROWS: usize = 65_536;

pub(super) static STEP_PROF_ROWS: std::sync::Mutex<Vec<StepProfRow>> = std::sync::Mutex::new(Vec::new());

pub(super) fn stepprof_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("INKWELL_STEPPROF").is_some())
}

pub(super) fn stepprof_dur(a: std::time::Instant, b: std::time::Instant) -> u64 {
    u64::try_from(b.duration_since(a).as_micros()).unwrap_or(u64::MAX)
}

pub(super) fn stepprof_push(row: StepProfRow) {
    let mut rows = STEP_PROF_ROWS.lock().expect("stepprof mutex");
    if rows.len() >= STEP_PROF_MAX_ROWS { return; }
    rows.push(row);
}

/// Print aggregate cached-step host timings collected under `INKWELL_STEPPROF`.
pub fn stepprof_dump() {
    let rows = STEP_PROF_ROWS.lock().expect("stepprof mutex").clone();
    if rows.is_empty() { return; }
    eprintln!("STEPPROF rows={} us/token: field mean p50 p90 max", rows.len());
    let fields: [(&str, fn(StepProfRow) -> u64); 9] = [
        ("marshal", |r| r.marshal), ("embd", |r| r.embd), ("h2d", |r| r.h2d),
        ("prefetch", |r| r.prefetch), ("sched", |r| r.sched), ("tailq", |r| r.tailq),
        ("premarshal", |r| r.premarshal), ("wait", |r| r.wait), ("total", |r| r.total),
    ];
    for (name, get) in fields {
        let mut v: Vec<u64> = rows.iter().map(|&r| get(r)).collect();
        v.sort_unstable();
        let mean = v.iter().sum::<u64>() as f64 / v.len() as f64;
        eprintln!("STEPPROF {name:<10} {:.1} {} {} {}", mean, v[v.len() / 2], v[v.len() * 9 / 10], v[v.len() - 1]);
    }
}
