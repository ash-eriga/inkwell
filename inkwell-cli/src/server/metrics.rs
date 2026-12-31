//! Lock-free counters behind `GET /metrics`, rendered as Prometheus text.
//!
//! The inference worker is the only thread that touches the backend, so it
//! copies the engine's state into atomics here after each job. A scrape reads
//! those atomics and never waits for a generation to finish.

use std::fmt::{Display, Write as _};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
use crate::backend::{Backend, GenStats, WarmStats};

/// Prometheus text exposition format 0.0.4.
pub(super) const CONTENT_TYPE: &str = "text/plain; version=0.0.4; charset=utf-8";

/// Upper bounds for whole-request latencies, in microseconds.
pub(super) const LATENCY_US_BOUNDS: [u64; 14] = [
    10_000, 25_000, 50_000, 100_000, 250_000, 500_000, 1_000_000, 2_500_000,
    5_000_000, 10_000_000, 30_000_000, 60_000_000, 120_000_000, 300_000_000,
];

/// Upper bounds for inter-token latencies, in microseconds.
pub(super) const ITL_US_BOUNDS: [u64; 10] = [
    5_000, 10_000, 15_000, 20_000, 30_000, 50_000, 75_000, 100_000, 250_000, 500_000,
];

/// A fixed-bucket histogram of microsecond values.
///
/// Buckets hold their own counts and are cumulated at render time. The total is
/// derived from them there, so `+Inf` and `_count` agree even when a scrape
/// races an observation.
#[derive(Debug)]
pub(super) struct AtomicHistogram<const N: usize> {
    bounds: &'static [u64; N],
    buckets: [AtomicU64; N],
    inf: AtomicU64,
    sum: AtomicU64,
}

impl<const N: usize> AtomicHistogram<N> {
    fn new(bounds: &'static [u64; N]) -> Self {
        Self {
            bounds,
            buckets: std::array::from_fn(|_| AtomicU64::new(0)),
            inf: AtomicU64::new(0),
            sum: AtomicU64::new(0),
        }
    }

    /// Record one value; bucket bounds are inclusive.
    pub(super) fn observe(&self, micros: u64) {
        let bucket = self
            .bounds
            .iter()
            .zip(&self.buckets)
            .find(|(bound, _)| micros <= **bound)
            .map_or(&self.inf, |(_, bucket)| bucket);
        add(bucket, 1);
        add(&self.sum, micros);
    }
}

/// Which endpoint queued a job.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RouteLabel {
    ChatCompletions,
    Completions,
    Responses,
    Messages,
    PrefixWarm,
    Tokenize,
}

impl RouteLabel {
    const ALL: [Self; 6] = [
        Self::ChatCompletions,
        Self::Completions,
        Self::Responses,
        Self::Messages,
        Self::PrefixWarm,
        Self::Tokenize,
    ];

    const fn as_str(self) -> &'static str {
        match self {
            Self::ChatCompletions => "chat_completions",
            Self::Completions => "completions",
            Self::Responses => "responses",
            Self::Messages => "messages",
            Self::PrefixWarm => "prefix_warm",
            Self::Tokenize => "tokenize",
        }
    }
}

/// How a job ended. Unlike the wire `finish_reason`, this tells a client that
/// went away apart from a reply that stopped on its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum FinishLabel {
    Stop,
    Length,
    ToolCalls,
    Cancelled,
    Error,
}

impl FinishLabel {
    const ALL: [Self; 5] = [
        Self::Stop,
        Self::Length,
        Self::ToolCalls,
        Self::Cancelled,
        Self::Error,
    ];

    const fn as_str(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
            Self::ToolCalls => "tool_calls",
            Self::Cancelled => "cancelled",
            Self::Error => "error",
        }
    }
}

/// Every metric the server exposes. All accesses are relaxed: each value stands
/// alone and none of them orders other memory.
#[derive(Debug)]
pub(super) struct ServerMetrics {
    started_at: Instant,
    /// Finished jobs, indexed by route then finish.
    requests: [[AtomicU64; 5]; 6],
    pub(super) queue_rejections_full: AtomicU64,
    pub(super) queue_rejections_conn_cap: AtomicU64,
    pub(super) queue_rejections_warm_busy: AtomicU64,
    prompt_tokens_total: AtomicU64,
    prompt_tokens_cached_total: AtomicU64,
    completion_tokens_total: AtomicU64,
    prefill_time_us_total: AtomicU64,
    decode_time_us_total: AtomicU64,
    ttft_us: AtomicHistogram<14>,
    pub(super) request_duration_us: AtomicHistogram<14>,
    inter_token_latency_us: AtomicHistogram<10>,
    pub(super) requests_queued: AtomicU64,
    request_in_flight: AtomicU64,
    vram_bytes: AtomicU64,
    pinned_bytes: AtomicU64,
    experts_resident: AtomicU64,
    experts_total: AtomicU64,
    ssd_expert_reads: AtomicU64,
    prefix_checkpoint_tokens: AtomicU64,
    mtp_drafts_configured: AtomicU64,
}

impl ServerMetrics {
    pub(super) fn new() -> Self {
        Self {
            started_at: Instant::now(),
            requests: std::array::from_fn(|_| std::array::from_fn(|_| AtomicU64::new(0))),
            queue_rejections_full: AtomicU64::new(0),
            queue_rejections_conn_cap: AtomicU64::new(0),
            queue_rejections_warm_busy: AtomicU64::new(0),
            prompt_tokens_total: AtomicU64::new(0),
            prompt_tokens_cached_total: AtomicU64::new(0),
            completion_tokens_total: AtomicU64::new(0),
            prefill_time_us_total: AtomicU64::new(0),
            decode_time_us_total: AtomicU64::new(0),
            ttft_us: AtomicHistogram::new(&LATENCY_US_BOUNDS),
            request_duration_us: AtomicHistogram::new(&LATENCY_US_BOUNDS),
            inter_token_latency_us: AtomicHistogram::new(&ITL_US_BOUNDS),
            requests_queued: AtomicU64::new(0),
            request_in_flight: AtomicU64::new(0),
            vram_bytes: AtomicU64::new(0),
            pinned_bytes: AtomicU64::new(0),
            experts_resident: AtomicU64::new(0),
            experts_total: AtomicU64::new(0),
            ssd_expert_reads: AtomicU64::new(0),
            prefix_checkpoint_tokens: AtomicU64::new(0),
            mtp_drafts_configured: AtomicU64::new(0),
        }
    }

    /// Copy the engine's state into the gauges. Only the worker calls this.
    pub(super) fn refresh_engine(&self, backend: &dyn Backend) {
        if let Some((device, pinned)) = backend.memory_bytes() {
            set(&self.vram_bytes, device as u64);
            set(&self.pinned_bytes, pinned as u64);
        }
        #[cfg(feature = "cuda")]
        if let Some(summary) = backend.runtime_summary() {
            set(&self.experts_resident, summary.experts_resident as u64);
            set(&self.experts_total, summary.experts_total as u64);
            set(&self.ssd_expert_reads, summary.ssd_expert_reads);
            set(&self.mtp_drafts_configured, summary.mtp_drafts as u64);
        }
        set(&self.prefix_checkpoint_tokens, backend.prefix_checkpoint_len() as u64);
    }

    /// Count one finished job.
    pub(super) fn record_request(&self, route: RouteLabel, finish: FinishLabel) {
        add(&self.requests[route as usize][finish as usize], 1);
    }

    /// Record how long a generation took to stream its first chunk.
    pub(super) fn record_first_token(&self, elapsed: Duration) {
        self.ttft_us.observe(duration_us(elapsed));
    }

    /// Record the work one generation did. `elapsed` runs from queueing to the
    /// end of the reply.
    pub(super) fn record_generation(&self, stats: &GenStats, finish: FinishLabel, elapsed: Duration) {
        let decode_us = millis_to_us(stats.decode_ms);
        let completion_tokens = stats.completion_tokens as u64;
        self.record_prompt(stats.prompt_tokens, stats.prompt_tokens.saturating_sub(stats.prefilled_tokens));
        add(&self.completion_tokens_total, completion_tokens);
        add(&self.prefill_time_us_total, millis_to_us(stats.prefill_ms));
        add(&self.decode_time_us_total, decode_us);
        // A client that left before the first token says nothing about latency.
        if finish == FinishLabel::Cancelled && completion_tokens == 0 {
            return;
        }
        self.request_duration_us.observe(duration_us(elapsed));
        if let Some(mean) = decode_us.checked_div(completion_tokens) {
            self.inter_token_latency_us.observe(mean);
        }
    }

    /// Record one completed prefix warmup.
    pub(super) fn record_warm(&self, stats: &WarmStats, elapsed: Duration) {
        self.record_prompt(stats.prompt_tokens, stats.cached_prompt_tokens);
        self.record_prefill_time(elapsed);
    }

    /// Record prefill time alone, for a prefill cancelled before it could
    /// report its token counts.
    pub(super) fn record_prefill_time(&self, elapsed: Duration) {
        add(&self.prefill_time_us_total, duration_us(elapsed));
    }

    fn record_prompt(&self, tokens: usize, cached: usize) {
        add(&self.prompt_tokens_total, tokens as u64);
        add(&self.prompt_tokens_cached_total, cached as u64);
    }

    /// Render every metric in the Prometheus 0.0.4 text format.
    pub(super) fn render_prometheus(&self, model_id: &str, max_ctx: usize, active_conns: u64) -> String {
        let mut out = Exposition {
            text: String::with_capacity(16 * 1024),
            model: escape_label(model_id),
        };
        self.render_server(&mut out, active_conns);
        self.render_requests(&mut out);
        self.render_engine(&mut out, max_ctx);
        out.text
    }

    fn render_server(&self, out: &mut Exposition, active_conns: u64) {
        out.model_metric("inkwell_up", "gauge", "Whether the server is running.", &1);
        let uptime = seconds(duration_us(self.started_at.elapsed()));
        out.model_metric(
            "inkwell_server_uptime_seconds",
            "gauge",
            "Seconds since the server started.",
            &uptime,
        );
        out.model_metric(
            "inkwell_active_connections",
            "gauge",
            "Open HTTP connections.",
            &active_conns,
        );
        out.model_metric(
            "inkwell_requests_queued",
            "gauge",
            "Jobs waiting for the inference worker.",
            &get(&self.requests_queued),
        );
        out.model_metric(
            "inkwell_request_in_flight",
            "gauge",
            "Jobs the inference worker is running.",
            &get(&self.request_in_flight),
        );
    }

    fn render_requests(&self, out: &mut Exposition) {
        let name = "inkwell_requests_total";
        out.family(name, "counter", "Jobs the inference worker finished, by route and outcome.");
        for route in RouteLabel::ALL {
            for finish in FinishLabel::ALL {
                let labels = format!(
                    ",route=\"{}\",finish_reason=\"{}\"",
                    route.as_str(),
                    finish.as_str()
                );
                out.sample(name, &labels, &get(&self.requests[route as usize][finish as usize]));
            }
        }
        let name = "inkwell_queue_rejections_total";
        out.family(name, "counter", "Requests refused before reaching the inference worker.");
        for (reason, count) in [
            ("queue_full", &self.queue_rejections_full),
            ("conn_cap", &self.queue_rejections_conn_cap),
            ("warm_busy", &self.queue_rejections_warm_busy),
        ] {
            out.sample(name, &format!(",reason=\"{reason}\""), &get(count));
        }
        for (name, help, value) in [
            ("inkwell_prompt_tokens_total", "Prompt tokens of generations and prefix warmups.", &self.prompt_tokens_total),
            ("inkwell_prompt_tokens_cached_total", "Prompt tokens served from the prefix checkpoint.", &self.prompt_tokens_cached_total),
            ("inkwell_completion_tokens_total", "Tokens generated.", &self.completion_tokens_total),
        ] {
            out.model_metric(name, "counter", help, &get(value));
        }
        for (name, help, value) in [
            ("inkwell_prefill_seconds_total", "Time spent in prefill.", &self.prefill_time_us_total),
            ("inkwell_decode_seconds_total", "Time spent in decode.", &self.decode_time_us_total),
        ] {
            out.model_metric(name, "counter", help, &seconds(get(value)));
        }
        out.histogram(
            "inkwell_time_to_first_token_seconds",
            "Time from queueing a generation to its first streamed chunk.",
            &self.ttft_us,
        );
        out.histogram(
            "inkwell_inter_token_latency_seconds",
            "Mean decode time per generated token, observed once per generation.",
            &self.inter_token_latency_us,
        );
        out.histogram(
            "inkwell_request_duration_seconds",
            "Time from queueing a generation to the end of its reply.",
            &self.request_duration_us,
        );
    }

    fn render_engine(&self, out: &mut Exposition, max_ctx: usize) {
        out.model_metric("inkwell_model_context_tokens", "gauge", "Context window of the loaded model.", &max_ctx);
        for (name, kind, help, value) in [
            ("inkwell_model_vram_bytes", "gauge", "Device memory the loaded model reports.", &self.vram_bytes),
            ("inkwell_model_pinned_bytes", "gauge", "Pinned host memory the loaded model reports.", &self.pinned_bytes),
            ("inkwell_experts_resident", "gauge", "Experts resident in memory.", &self.experts_resident),
            ("inkwell_experts_total", "gauge", "Experts in the checkpoint.", &self.experts_total),
            ("inkwell_ssd_expert_reads_total", "counter", "Expert reads that went to the checkpoint on disk.", &self.ssd_expert_reads),
            ("inkwell_prefix_checkpoint_tokens", "gauge", "Tokens held by the reusable prefix checkpoint.", &self.prefix_checkpoint_tokens),
            ("inkwell_mtp_drafts_configured", "gauge", "Configured MTP draft limit.", &self.mtp_drafts_configured),
        ] {
            out.model_metric(name, kind, help, &get(value));
        }
    }
}

/// Moves one job from queued to in flight, and out of flight when dropped, so
/// no exit from the worker's job path can leak the gauge.
#[derive(Debug)]
#[must_use]
pub(super) struct InFlightGuard<'a>(&'a ServerMetrics);

impl<'a> InFlightGuard<'a> {
    pub(super) fn dequeue(metrics: &'a ServerMetrics) -> Self {
        metrics.requests_queued.fetch_sub(1, Ordering::Relaxed);
        add(&metrics.request_in_flight, 1);
        Self(metrics)
    }
}

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        self.0.request_in_flight.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Prometheus text under construction.
struct Exposition {
    text: String,
    /// Escaped `model` label value.
    model: String,
}

impl Exposition {
    /// Announce a metric family ahead of its samples.
    fn family(&mut self, name: &str, kind: &str, help: &str) {
        let _ = writeln!(self.text, "# HELP {name} {help}\n# TYPE {name} {kind}");
    }

    /// One sample labelled with the model; `labels` holds any further
    /// `,key="value"` pairs.
    fn sample(&mut self, name: &str, labels: &str, value: &dyn Display) {
        let _ = writeln!(self.text, "{name}{{model=\"{}\"{labels}}} {value}", self.model);
    }

    /// A family with one sample for the served model.
    fn model_metric(&mut self, name: &str, kind: &str, help: &str, value: &dyn Display) {
        self.family(name, kind, help);
        self.sample(name, "", value);
    }

    fn histogram<const N: usize>(&mut self, name: &str, help: &str, histogram: &AtomicHistogram<N>) {
        self.family(name, "histogram", help);
        let bucket_name = format!("{name}_bucket");
        let mut cumulative = 0;
        for (bound, count) in histogram.bounds.iter().zip(&histogram.buckets) {
            cumulative += get(count);
            self.sample(&bucket_name, &format!(",le=\"{}\"", seconds(*bound)), &cumulative);
        }
        cumulative += get(&histogram.inf);
        self.sample(&bucket_name, ",le=\"+Inf\"", &cumulative);
        self.sample(&format!("{name}_sum"), "", &seconds(get(&histogram.sum)));
        self.sample(&format!("{name}_count"), "", &cumulative);
    }
}

fn get(value: &AtomicU64) -> u64 {
    value.load(Ordering::Relaxed)
}

fn set(gauge: &AtomicU64, value: u64) {
    gauge.store(value, Ordering::Relaxed);
}

/// Add to a counter or gauge.
pub(super) fn add(counter: &AtomicU64, amount: u64) {
    counter.fetch_add(amount, Ordering::Relaxed);
}

fn duration_us(duration: Duration) -> u64 {
    u64::try_from(duration.as_micros()).unwrap_or(u64::MAX)
}

fn millis_to_us(millis: f64) -> u64 {
    Duration::try_from_secs_f64(millis / 1000.0).map_or(0, duration_us)
}

/// Exact decimal seconds without trailing zeros.
fn seconds(micros: u64) -> String {
    let text = format!("{}.{:06}", micros / 1_000_000, micros % 1_000_000);
    text.trim_end_matches('0').trim_end_matches('.').to_owned()
}

/// Escape a label value as the text format requires.
fn escape_label(value: &str) -> String {
    value
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}
