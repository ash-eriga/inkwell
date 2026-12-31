use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Sender, SyncSender};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use crate::backend::{Backend, EngineError, GenChunk, GenParams, GenStats, WarmStats};
use crate::chat_template::{encode_parts, PromptPart};
use crate::prepared::{PrepareContext, PreparedRequest};
use super::STOP_SERVER;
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
    pub(super) jobs: Option<SyncSender<InferJob>>,
    pub(super) active_conns: AtomicU64,
    pub(super) prefix_reuse: bool,
    pub(super) priority: Mutex<Priority>,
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

    #[cfg(all(unix, test))]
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
    /// Text to tokenize, without generation.
    Tokenize {
        /// Text to encode.
        text: String,
        /// Whether special tokens in the text are matched.
        special: bool,
    },
    /// Rendered prompt to tokenize, without generation.
    TokenizeParts(Vec<PromptPart>),
}

/// One event the worker reports back to the connection that queued the job.
#[derive(Debug)]
pub(super) enum JobEvent {
    /// A streamed piece of the reply.
    Chunk(GenChunk),
    /// Token ids answering a tokenize job.
    Tokens(Vec<u32>),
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
            PromptInput::Prepared { .. }
            | PromptInput::Tokenize { .. }
            | PromptInput::TokenizeParts(_) => JobKind::Foreground,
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

/// Finish a tokenize job, skipping the work when its client already left.
fn answer_tokenize(
    info: &ServerInfo,
    cancel: &AtomicBool,
    reply: &Sender<JobEvent>,
    encode: impl FnOnce() -> Result<Vec<u32>, EngineError>,
) {
    let answer = if cancel.load(Ordering::Relaxed) {
        let (status, code, message) = busy("tokenize request was cancelled");
        JobEvent::Err { status, code, message }
    } else {
        encode().map_or_else(|error| job_error(&error), JobEvent::Tokens)
    };
    finish_job(info, JobKind::Foreground);
    let _ = reply.send(answer);
}

/// Run one queued job: encode, then generate, reporting every step on the reply
/// channel. This is the only place the backend is touched, which is why the
/// cancellation check and the error mapping are identical for every route.
pub(super) fn dispatch_job(backend: &mut dyn Backend, job: InferJob, info: &ServerInfo) {
    let InferJob {
        prompt,
        cancel,
        reply,
    } = job;
    let (ids, params, strict_eval) = match prompt {
        PromptInput::Prepared { parts, params, strict_eval } => {
            if cancel.load(Ordering::Acquire) {
                finish_job(info, JobKind::Foreground);
                let _ = reply.send(cancelled_event("request was cancelled"));
                return;
            }
            match encode_parts(&|text, special| backend.encode(text, special), &parts) {
                Ok(ids) => {
                    if cancel.load(Ordering::Relaxed) {
                        finish_job(info, JobKind::Foreground);
                        let _ = reply.send(job_error(&EngineError::Cancelled));
                        return;
                    }
                    (ids, params, strict_eval)
                }
                Err(error) => {
                    finish_job(info, JobKind::Foreground);
                    let _ = reply.send(job_error(&error));
                    return;
                }
            }
        }
        PromptInput::Warm(parts) => {
            let result = if cancel.load(Ordering::Relaxed) {
                warm_cancelled()
            } else {
                let result = encode_parts(&|text, special| backend.encode(text, special), &parts)
                    .and_then(|ids| {
                        if cancel.load(Ordering::Relaxed) {
                            return Err(EngineError::Cancelled);
                        }
                        backend.warm_prefix(&ids, &cancel)
                    });
                match result {
                    Ok(stats) => JobEvent::Warmed(stats),
                    Err(EngineError::Cancelled) => warm_cancelled(),
                    Err(error) => job_error(&error),
                }
            };
            finish_job(info, JobKind::Warm);
            let _ = reply.send(result);
            return;
        }
        PromptInput::Tokenize { text, special } => {
            answer_tokenize(info, &cancel, &reply, || backend.encode(&text, special));
            return;
        }
        PromptInput::TokenizeParts(parts) => {
            answer_tokenize(info, &cancel, &reply, || {
                encode_parts(&|text, special| backend.encode(text, special), &parts)
            });
            return;
        }
    };
    if cancel.load(Ordering::Acquire) {
        finish_job(info, JobKind::Foreground);
        let _ = reply.send(cancelled_event("request was cancelled"));
        return;
    }
    let result = backend.generate(&ids, &params, &cancel, &mut |chunk| {
        !STOP_SERVER.load(Ordering::Relaxed)
            && !cancel.load(Ordering::Relaxed)
            && reply.send(JobEvent::Chunk(chunk)).is_ok()
    });
    finish_job(info, JobKind::Foreground);
    match result {
        Ok(stats) => {
            if strict_eval {
                stats.emit_eval_stats();
            }
            let _ = reply.send(JobEvent::Done(stats));
        }
        Err(error) => {
            let _ = reply.send(job_error(&error));
        }
    }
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
        return Err(busy("inference worker is busy; prefix warmup was not queued"));
    }
    let cancel = matches!(kind, JobKind::Warm).then(|| Arc::clone(&job.cancel));
    match info.jobs()?.try_send(job) {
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
        Err(mpsc::TrySendError::Full(_)) => Err((
            503,
            "service_unavailable",
            "inference queue is full".to_owned(),
        )),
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
) -> Result<(Arc<AtomicBool>, mpsc::Receiver<JobEvent>), HttpError> {
    let cancel = Arc::new(AtomicBool::new(false));
    let (reply, events) = mpsc::channel();
    submit_job(info, InferJob {
        prompt: PromptInput::Prepared {
            parts: request.parts,
            params: request.params,
            strict_eval: info.prepare.strict_eval,
        },
        cancel: Arc::clone(&cancel),
        reply,
    })?;
    Ok((cancel, events))
}

/// `503` when it stopped without answering.
pub(super) fn await_tokens(rx: &mpsc::Receiver<JobEvent>, timeout: Duration) -> Result<Vec<u32>, HttpError> {
    match rx.recv_timeout(timeout) {
        Ok(JobEvent::Tokens(ids)) => Ok(ids),
        Ok(JobEvent::Err { status, code, message }) => Err((status, code, message)),
        // Generation events are not answers to a tokenize job: treat a mismatch
        // as an engine fault instead of hanging on for the real reply.
        Ok(JobEvent::Chunk(_) | JobEvent::Done(_) | JobEvent::Warmed(_)) => Err((
            500,
            "internal_error",
            "engine sent a generation event to a tokenize request".to_owned(),
        )),
        Err(mpsc::RecvTimeoutError::Timeout) => Err((
            504,
            "gateway_timeout",
            format!(
                "engine did not tokenize the prompt within {}s; retry",
                timeout.as_secs()
            ),
        )),
        Err(mpsc::RecvTimeoutError::Disconnected) => Err((
            503,
            "service_unavailable",
            "engine stopped before tokenize completed".to_owned(),
        )),
    }
}
