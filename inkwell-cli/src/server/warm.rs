use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::Instant;

use inkwell_core::ModelKind;
use serde_json::json;

use crate::chat_template::remove_assistant_seed;

use super::PEER_POLL_INTERVAL;
use super::admission::{InferJob, JobEvent, PromptInput, ServerInfo, submit_job};
use super::http::{write_error, write_json};
use super::metrics::RouteLabel;
use super::routes::{prepare_chat, respond_error};
use super::streaming::peer_hung_up;

pub(super) fn handle_warm(stream: &mut TcpStream, body: &[u8], info: &ServerInfo) -> Result<(), String> {
    if !info.prefix_reuse || info.prepare.kind != ModelKind::Qwen4_35BA3B {
        return write_error(stream, 400, "unsupported", "prefix warming requires a local Qwen4 server");
    }
    let mut parts = match prepare_chat(body, info) {
        Ok(prepared) => prepared.request.parts,
        Err(error) => return respond_error(stream, &error),
    };
    // A real request appends the user's turn here, not an assistant seed.
    remove_assistant_seed(&mut parts);
    let cancel = Arc::new(AtomicBool::new(false));
    let (reply, events) = mpsc::channel();
    if let Err(error) = submit_job(info, InferJob {
        prompt: PromptInput::Warm(parts),
        route: RouteLabel::PrefixWarm,
        queued_at: Instant::now(),
        cancel: Arc::clone(&cancel),
        reply,
    }) {
        return respond_error(stream, &error);
    }
    loop {
        match events.recv_timeout(PEER_POLL_INTERVAL) {
            Ok(JobEvent::Warmed(stats)) => return write_json(stream, 200, &json!(stats)),
            Ok(JobEvent::Err { status, code, message }) => return write_error(stream, status, code, &message),
            Ok(_) => return write_error(stream, 500, "internal_error", "unexpected prefix warmup response"),
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                return write_error(stream, 503, "service_unavailable", "engine stopped before prefix warmup completed");
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if peer_hung_up(stream) {
                    cancel.store(true, Ordering::Relaxed);
                    return Ok(());
                }
            }
        }
    }
}
