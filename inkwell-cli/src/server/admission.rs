use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Sender, SyncSender};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use crate::backend::{Backend, EngineError, GenChunk, GenParams, GenStats, SharedEncoder, WarmStats};
use crate::chat_template::{encode_parts, PromptPart};
use crate::prepared::{PrepareContext, PreparedRequest};
use super::STOP_SERVER;
use super::metrics::{self, FinishLabel, InFlightGuard, RouteLabel, ServerMetrics};
use super::routes::HttpError;

/// State every connection reads.
#[derive(Debug)]
pub(super) struct ServerInfo {
    pub(super) model_id: String,
    /// Serve requests naming any model (`--accept-any-model`).
    pub(super) accept_any_model: bool,
    pub(super) max_ctx: usize,
    pub(super) default_effort: f32,
    pub(super) prepare: PrepareContext,
    pub(super) created: u64,
    /// Token counting without the inference worker.
    pub(super) encoder: SharedEncoder,
    pub(super) jobs: Option<SyncSender<InferJob>>,
    pub(super) active_conns: AtomicU64,
    pub(super) prefix_reuse: bool,
    pub(super) priority: Mutex<Priority>,
    pub(super) metrics: ServerMetrics,
}

#[derive(Debug, Default)]
pub(super) struct Priority {
    foreground: usize,
    warm: Option<Arc<AtomicBool>>,
}

impl ServerInfo {
    /// The queue to the inference worker.
    fn jobs(&self) -> Result<&SyncSender<InferJob>, HttpError> {
        self.jobs
            .as_ref()
            .ok_or((503, "service_unavailable", "inference worker unavailable".to_owned()))
    }

    /// Same state with the job queue attached.
    pub(super) fn with_jobs(self, jobs: SyncSender<InferJob>) -> Self {
        Self {
            jobs: Some(jobs),
            ..self
        }
    }

    /// Token ids of a rendered prompt, encoded on the calling thread.
    ///
    /// This never enters the job queue, so it answers during a long prefill
    /// and does not preempt a prefix warm-up the way a generation does.
    pub(super) fn tokenize(&self, parts: &[PromptPart]) -> Result<Vec<u32>, HttpError> {
        self.encoder
            .encode_parts(parts)
            .map_err(|error| (error.http_status(), error.error_code(), error.to_string()))
    }

    #[cfg(test)]
    pub(super) fn foreground_count(&self) -> usize {
        self.priority.lock().expect("job priority lock").foreground
    }
}

/// A queued job, already validated and rendered.
#[derive(Debug)]
pub(super) enum PromptInput {
    /// Prompt prepared through the shared request path.
    Prepared {
        /// Rendered prompt parts.
        parts: Vec<PromptPart>,
        /// Resolved sampling knobs.
        params: GenParams,
        strict_eval: bool,
    },
    Warm(Vec<PromptPart>),
}

/// One event the worker reports back to the connection that queued the job.
#[derive(Debug)]
pub(super) enum JobEvent {
    /// A streamed piece of the reply.
    Chunk(GenChunk),
    Warmed(WarmStats),
    /// The reply finished.
    Done(GenStats),
    /// Terminal failure, with the status and code it must surface as.
    Err {
        /// HTTP status for the client.
        status: u16,
        /// Machine-readable `error.code`.
        code: &'static str,
        /// Human-readable detail.
        message: String,
    },
}

/// One unit of work for the inference worker.
#[derive(Debug)]
pub(super) struct InferJob {
    /// What to encode and generate.
    pub(super) prompt: PromptInput,
    /// Endpoint the job came from.
    pub(super) route: RouteLabel,
    /// When the connection thread queued it: request latency includes the wait.
    pub(super) queued_at: Instant,
    /// Flipped by the connection thread when the client is gone.
    pub(super) cancel: Arc<AtomicBool>,
    /// Where events go.
    pub(super) reply: Sender<JobEvent>,
}

#[derive(Clone, Copy)]
enum JobKind {
    Foreground,
    Warm,
}

impl InferJob {
    fn kind(&self) -> JobKind {
        match self.prompt {
            PromptInput::Prepared { .. } => JobKind::Foreground,
            PromptInput::Warm(_) => JobKind::Warm,
        }
    }
}

fn finish_job(info: &ServerInfo, kind: JobKind) {
    let mut priority = info.priority.lock().expect("job priority lock");
    match kind {
        JobKind::Foreground => priority.foreground -= 1,
        JobKind::Warm => priority.warm = None,
    }
}

fn busy(message: &str) -> HttpError {
    (503, "service_unavailable", message.to_owned())
}

fn cancelled_event(message: &str) -> JobEvent {
    JobEvent::Err {
        status: 503,
        code: "service_unavailable",
        message: message.to_owned(),
    }
}

fn warm_cancelled() -> JobEvent {
    cancelled_event("prefix warmup was cancelled")
}

/// Translate an engine failure into the event the waiting client sees.
pub(super) fn job_error(error: &EngineError) -> JobEvent {
    JobEvent::Err {
        status: error.http_status(),
        code: error.error_code(),
        message: error.to_string(),
    }
}

/// Run one queued job: encode, then generate, reporting every step on the reply
/// channel. This is the only place the backend is touched, which is why the
/// cancellation check and the error mapping are identical for every route.
pub(super) fn dispatch_job(backend: &mut dyn Backend, job: &InferJob, info: &ServerInfo) {
    let metrics = &info.metrics;
    let in_flight = InFlightGuard::dequeue(metrics);
    let (event, finish) = match &job.prompt {
        PromptInput::Prepared { parts, params, strict_eval } => {
            match run_generation(backend, parts, params, job, metrics) {
                Ok((stats, finish)) => {
                    if *strict_eval {
                        stats.emit_eval_stats();
                    }
                    (JobEvent::Done(stats), finish)
                }
                Err(EngineError::Cancelled) => {
                    (cancelled_event("request was cancelled"), FinishLabel::Cancelled)
                }
                Err(error) => (job_error(&error), FinishLabel::Error),
            }
        }
        PromptInput::Warm(parts) => match run_warm(backend, parts, &job.cancel, metrics) {
            Ok(stats) => (JobEvent::Warmed(stats), FinishLabel::Stop),
            Err(EngineError::Cancelled) => (warm_cancelled(), FinishLabel::Cancelled),
            Err(error) => (job_error(&error), FinishLabel::Error),
        },
    };
    finish_job(info, job.kind());
    // Settled before the final event, so a client that has its reply already
    // sees the request in `/metrics`.
    metrics.record_request(job.route, finish);
    metrics.refresh_engine(backend);
    drop(in_flight);
    let _ = job.reply.send(event);
}

/// Encode and generate one reply, streaming its chunks to the client.
fn run_generation(
    backend: &mut dyn Backend,
    parts: &[PromptPart],
    params: &GenParams,
    job: &InferJob,
    metrics: &ServerMetrics,
) -> Result<(GenStats, FinishLabel), EngineError> {
    if job.cancel.load(Ordering::Acquire) {
        return Err(EngineError::Cancelled);
    }
    let ids = encode_parts(&|text, special| backend.encode(text, special), parts)?;
    if job.cancel.load(Ordering::Relaxed) {
        return Err(EngineError::Cancelled);
    }
    let started = Instant::now();
    let mut first_chunk = None;
    let mut saw_tool_call = false;
    let result = backend.generate(&ids, params, &job.cancel, &mut |chunk| {
        if STOP_SERVER.load(Ordering::Relaxed) || job.cancel.load(Ordering::Relaxed) {
            return false;
        }
        if first_chunk.is_none() {
            first_chunk = Some(Instant::now());
        }
        saw_tool_call |= matches!(chunk, GenChunk::ToolCall(_));
        job.reply.send(JobEvent::Chunk(chunk)).is_ok()
    });
    if let Some(at) = first_chunk {
        metrics.record_first_token(at.duration_since(job.queued_at));
    }
    match result {
        Ok(stats) => {
            let finish = if stats.cancelled || job.cancel.load(Ordering::Relaxed) {
                FinishLabel::Cancelled
            } else if stats.finish_reason == "length" {
                FinishLabel::Length
            } else if saw_tool_call && stats.finish_reason == "stop" {
                FinishLabel::ToolCalls
            } else {
                FinishLabel::Stop
            };
            metrics.record_generation(&stats, finish, job.queued_at.elapsed());
            Ok((stats, finish))
        }
        Err(error) => {
            if error == EngineError::Cancelled {
                metrics.record_prefill_time(started.elapsed());
            }
            Err(error)
        }
    }
}

/// Encode and prefill one prefix, giving up as soon as `cancel` is set.
fn run_warm(
    backend: &mut dyn Backend,
    parts: &[PromptPart],
    cancel: &AtomicBool,
    metrics: &ServerMetrics,
) -> Result<WarmStats, EngineError> {
    if cancel.load(Ordering::Relaxed) {
        return Err(EngineError::Cancelled);
    }
    let ids = encode_parts(&|text, special| backend.encode(text, special), parts)?;
    if cancel.load(Ordering::Relaxed) {
        return Err(EngineError::Cancelled);
    }
    let started = Instant::now();
    let result = backend.warm_prefix(&ids, cancel);
    match &result {
        Ok(stats) => metrics.record_warm(stats, started.elapsed()),
        Err(EngineError::Cancelled) => metrics.record_prefill_time(started.elapsed()),
        Err(_) => {}
    }
    result
}

/// Queue one job behind the inference worker.
///
/// A full queue and a dead worker both answer 503, but they are different
/// failures: the queue clears on its own, a disconnected worker never does, so
/// the client is told which one happened.
pub(super) fn submit_job(info: &ServerInfo, job: InferJob) -> Result<(), HttpError> {
    let kind = job.kind();
    let mut priority = info.priority.lock().expect("job priority lock");
    if matches!(kind, JobKind::Warm) && (priority.foreground != 0 || priority.warm.is_some()) {
        metrics::add(&info.metrics.queue_rejections_warm_busy, 1);
        return Err(busy("inference worker is busy; prefix warmup was not queued"));
    }
    let cancel = matches!(kind, JobKind::Warm).then(|| Arc::clone(&job.cancel));
    let jobs = info.jobs()?;
    // Counted before the send: the worker can dequeue the job, and decrement
    // the gauge, before this thread runs again.
    metrics::add(&info.metrics.requests_queued, 1);
    let sent = jobs.try_send(job);
    if sent.is_err() {
        info.metrics.requests_queued.fetch_sub(1, Ordering::Relaxed);
    }
    match sent {
        Ok(()) => {
            match kind {
                JobKind::Foreground => {
                    priority.foreground += 1;
                    if let Some(warm) = &priority.warm {
                        warm.store(true, Ordering::Relaxed);
                    }
                }
                JobKind::Warm => priority.warm = cancel,
            }
            Ok(())
        }
        Err(mpsc::TrySendError::Full(_)) => {
            metrics::add(&info.metrics.queue_rejections_full, 1);
            Err(busy("inference queue is full"))
        }
        Err(mpsc::TrySendError::Disconnected(_)) => Err((
            503,
            "service_unavailable",
            "inference worker unavailable".to_owned(),
        )),
    }
}

/// Queue a prepared generation, returning its cancel flag and event channel.
pub(super) fn submit_prepared(
    info: &ServerInfo,
    request: PreparedRequest,
    route: RouteLabel,
) -> Result<(Arc<AtomicBool>, mpsc::Receiver<JobEvent>), HttpError> {
    let cancel = Arc::new(AtomicBool::new(false));
    let (reply, events) = mpsc::channel();
    submit_job(info, InferJob {
        prompt: PromptInput::Prepared {
            parts: request.parts,
            params: request.params,
            strict_eval: info.prepare.strict_eval,
        },
        route,
        queued_at: Instant::now(),
        cancel: Arc::clone(&cancel),
        reply,
    })?;
    Ok((cancel, events))
}
