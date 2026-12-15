use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Sender, SyncSender};
use std::sync::Arc;
use std::time::Duration;
use crate::backend::{Backend, EngineError, GenChunk, GenParams, GenStats};
use crate::chat_template::{encode_parts, PromptPart};
use super::STOP_SERVER;
use super::routes::HttpError;

/// State every connection reads.
#[derive(Debug)]
pub(super) struct ServerInfo {
    pub(super) model_id: String,
    pub(super) max_ctx: usize,
    pub(super) kind: inkwell_core::ModelKind,
    pub(super) default_effort: f32,
    pub(super) created: u64,
    pub(super) jobs: Option<SyncSender<InferJob>>,
    pub(super) active_conns: AtomicU64,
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
}

/// A queued job, already validated and rendered.
#[derive(Debug)]
pub(super) enum PromptInput {
    /// Chat prompt rendered to template/content parts.
    Chat {
        /// Prompt parts.
        parts: Vec<PromptPart>,
        /// Sampling knobs.
        params: GenParams,
    },
    /// Raw completion prompt text.
    Raw {
        /// Prompt text.
        text: String,
        /// Sampling knobs.
        params: GenParams,
    },
    /// Text to tokenize, without generation.
    Tokenize {
        /// Text to encode.
        text: String,
        /// Whether special tokens in the text are matched.
        special: bool,
    },
}

/// One event the worker reports back to the connection that queued the job.
#[derive(Debug)]
pub(super) enum JobEvent {
    /// A streamed piece of the reply.
    Chunk(GenChunk),
    /// Token ids answering a tokenize job.
    Tokens(Vec<u32>),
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
pub(super) fn dispatch_job(backend: &mut dyn Backend, job: InferJob) {
    let InferJob {
        prompt,
        cancel,
        reply,
    } = job;
    let (ids, params) = match prompt {
        PromptInput::Chat { parts, params } => {
            match encode_parts(&|text, special| backend.encode(text, special), &parts) {
                Ok(ids) => (ids, params),
                Err(error) => {
                    let _ = reply.send(job_error(&error));
                    return;
                }
            }
        }
        PromptInput::Raw { text, params } => match backend.encode(&text, false) {
            Ok(ids) => (ids, params),
            Err(error) => {
                let _ = reply.send(job_error(&error));
                return;
            }
        },
        PromptInput::Tokenize { text, special } => {
            let answer = if cancel.load(Ordering::Relaxed) {
                Err(JobEvent::Err {
                    status: 503,
                    code: "service_unavailable",
                    message: "tokenize request was cancelled".to_owned(),
                })
            } else {
                backend
                    .encode(&text, special)
                    .map_or_else(|error| Err(job_error(&error)), |ids| Ok(JobEvent::Tokens(ids)))
            };
            let _ = reply.send(answer.unwrap_or_else(std::convert::identity));
            return;
        }
    };
    let result = backend.generate(&ids, &params, &cancel, &mut |chunk| {
        !STOP_SERVER.load(Ordering::Relaxed)
            && !cancel.load(Ordering::Relaxed)
            && reply.send(JobEvent::Chunk(chunk)).is_ok()
    });
    match result {
        Ok(stats) => {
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
    match info.jobs()?.try_send(job) {
        Ok(()) => Ok(()),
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

/// `503` when it stopped without answering.
pub(super) fn await_tokens(rx: &mpsc::Receiver<JobEvent>, timeout: Duration) -> Result<Vec<u32>, HttpError> {
    match rx.recv_timeout(timeout) {
        Ok(JobEvent::Tokens(ids)) => Ok(ids),
        Ok(JobEvent::Err { status, code, message }) => Err((status, code, message)),
        // Generation events are not answers to a tokenize job: treat a mismatch
        // as an engine fault instead of hanging on for the real reply.
        Ok(JobEvent::Chunk(_) | JobEvent::Done(_)) => Err((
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
