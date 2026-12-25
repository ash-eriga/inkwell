use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self};
use std::sync::Arc;
use serde_json::{json, Value};
use crate::backend::validate_constraint;
use crate::chat_template::ChatMessage;
use crate::prepared::{PrepareError, PreparedRequest, RequestSurface};
use super::{MAX_TOKENIZE_BYTES, TOKENIZE_TIMEOUT, DEFAULT_MAX_TOKENS};
use super::admission::{ServerInfo, PromptInput, InferJob, submit_job, await_tokens};
use super::http::{HttpRequest, read_request, write_json, write_error_with_headers, write_error, write_no_content};
use super::sse::ReplyContext;
use super::types::{PromptKind, ChatRequest, CompletionRequest, TokenizeRequest};
use super::validation::{
    extract_content_text, json_type_name, parse_api_tool_calls, parse_chat_tools,
    parse_effort_value, parse_response_format, parse_tool_choice, resolve_request_constraint,
    validate_constrained_stop, validate_model,
};
use super::streaming::{unix_secs, next_id, stream_chat, finish_chat, stream_completion, finish_completion};

/// Routes with their method, in documentation order.
pub(super) const ROUTES: &[(&str, &str)] = &[
    ("/", "GET"),
    ("/health", "GET"),
    ("/v1/models", "GET"),
    ("/v1/chat/completions", "POST"),
    ("/v1/prefix/warm", "POST"),
    ("/v1/completions", "POST"),
    ("/tokenize", "POST"),
];

/// Methods a known route accepts, or `None` when the path is unknown.
pub(super) fn allowed_methods(path: &str) -> Option<&'static str> {
    match path {
        "/" | "/health" | "/v1/models" | "/v1/models/" => Some("GET"),
        "/v1/chat/completions" | "/v1/prefix/warm" | "/v1/completions" | "/tokenize" | "/v1/tokenize" => Some("POST"),
        other if model_id_from_path(other).is_some() => Some("GET"),
        _ => None,
    }
}

/// `{id}` from `/v1/models/{id}`, rejecting empty ids and deeper paths.
pub(super) fn model_id_from_path(path: &str) -> Option<&str> {
    let id = path.strip_prefix("/v1/models/")?;
    (!id.is_empty() && !id.contains('/')).then_some(id)
}

/// A single `model` object, shared by both model routes.
pub(super) fn model_object(info: &ServerInfo) -> Value {
    json!({
        "id": info.model_id,
        "object": "model",
        "created": info.created,
        "owned_by": "inkwell",
        "context_length": info.max_ctx,
        "max_model_len": info.max_ctx,
    })
}

/// Route paths in documentation order.
pub(super) fn route_paths() -> Vec<&'static str> {
    ROUTES.iter().map(|(path, _)| *path).collect()
}

/// Read and answer one connection.
pub(super) fn handle_conn(mut stream: TcpStream, info: &ServerInfo) -> Result<(), String> {
    let request = match read_request(&mut stream) {
        Ok(request) => request,
        Err(error) => {
            let code = if error.status == 408 {
                "request_timeout"
            } else {
                "invalid_request"
            };
            return write_error(&mut stream, error.status, code, &error.message);
        }
    };
    handle_request(&request, &mut stream, info)
}

/// Route one parsed request. Separated from [`handle_conn`] so the method/path
/// matrix is testable without a socket read.
pub(super) fn handle_request(
    request: &HttpRequest,
    stream: &mut TcpStream,
    info: &ServerInfo,
) -> Result<(), String> {
    if request.method == "OPTIONS" {
        // Only real routes answer a preflight: an unknown path stays a 404 so a
        // typo'd endpoint cannot look like a working one.
        return match allowed_methods(&request.path) {
            Some(_) => write_no_content(stream),
            None => unknown_endpoint(stream, "OPTIONS", &request.path),
        };
    }
    if let ("GET", Some(id)) = (request.method.as_str(), model_id_from_path(&request.path)) {
        return model_by_id(stream, id, info);
    }
    match (request.method.as_str(), request.path.as_str()) {
        ("GET", "/") => write_json(
            stream,
            200,
            &json!({ "service": "inkwell", "endpoints": route_paths() }),
        ),
        ("GET", "/health") => write_json(
            stream,
            200,
            &json!({
                "status": "ok",
                "model": info.model_id,
                "max_ctx": info.max_ctx,
                "active_conns": info.active_conns.load(Ordering::Relaxed),
                "endpoints": route_paths(),
            }),
        ),
        ("GET", "/v1/models" | "/v1/models/") => write_json(
            stream,
            200,
            &json!({ "object": "list", "data": [model_object(info)] }),
        ),
        ("POST", "/v1/chat/completions") => handle_chat(stream, &request.body, info),
        ("POST", "/v1/prefix/warm") => super::warm::handle_warm(stream, &request.body, info),
        ("POST", "/v1/completions") => handle_completions(stream, &request.body, info),
        ("POST", "/tokenize" | "/v1/tokenize") => handle_tokenize(stream, &request.body, info),
        _ => match allowed_methods(&request.path) {
            Some(allow) => write_error_with_headers(
                stream,
                405,
                "method_not_allowed",
                &format!(
                    "method {} is not allowed for {}; use {allow}",
                    request.method, request.path
                ),
                &format!("Allow: {allow}, OPTIONS\r\n"),
            ),
            None => unknown_endpoint(stream, &request.method, &request.path),
        },
    }
}

/// 404 for a path this server does not serve.
pub(super) fn unknown_endpoint(stream: &mut TcpStream, method: &str, path: &str) -> Result<(), String> {
    write_error(
        stream,
        404,
        "unknown_endpoint",
        &format!("unknown endpoint: {method} {path}"),
    )
}

/// Answer `/v1/models/{id}`: the served model, or a 404 naming the request id.
pub(super) fn model_by_id(stream: &mut TcpStream, id: &str, info: &ServerInfo) -> Result<(), String> {
    if id == info.model_id {
        return write_json(stream, 200, &model_object(info));
    }
    write_error(
        stream,
        404,
        "model_not_found",
        &format!("model '{id}' not found; this server serves '{}'", info.model_id),
    )
}

/// One queued HTTP rejection: status, `error.code`, and message.
pub(super) type HttpError = (u16, &'static str, String);

/// `400 invalid_request` for a client-side mistake.
pub(super) fn invalid_request(message: impl Into<String>) -> HttpError {
    (400, "invalid_request", message.into())
}

/// Write a rejection produced by request validation.
pub(super) fn respond_error(stream: &mut TcpStream, error: &HttpError) -> Result<(), String> {
    write_error(stream, error.0, error.1, &error.2)
}

/// A chat request that passed every check and is ready to queue.
#[derive(Debug)]
pub(super) struct PreparedChat {
    pub(super) request: PreparedRequest,
    pub(super) stream: bool,
    pub(super) include_usage: bool,
}

fn prepare_http_error(error: PrepareError) -> HttpError {
    match error {
        PrepareError::Engine(error) => invalid_request(error.to_string()),
        PrepareError::Request(message) => invalid_request(message),
        PrepareError::ModelConfig(message) => (500, "internal_error", message),
    }
}

/// Parse, validate and render a chat request body.
///
/// Every check that can fail runs before the first SSE byte, so a bad request
/// stays a plain `400` instead of a `200 OK` event stream carrying an error the
/// client has to notice. Rendering here also means tool-call JSON is parsed and
/// validated once per request: the worker only tokenizes the parts.
pub(super) fn prepare_chat(body: &[u8], info: &ServerInfo) -> Result<PreparedChat, HttpError> {
    let request: ChatRequest = serde_json::from_slice(body)
        .map_err(|e| invalid_request(format!("invalid JSON: {e}")))?;
    if request.messages.is_empty() {
        return Err(invalid_request("messages must not be empty"));
    }
    validate_model(request.model.as_deref(), &info.model_id)
        .map_err(|message| (404, "model_not_found", message))?;
    let effort = parse_effort_value(request.reasoning_effort.as_ref(), info.default_effort)
        .map_err(invalid_request)?;
    request.sampling.validate().map_err(invalid_request)?;
    // `max_completion_tokens` overrides `max_tokens`, so its floor is checked
    // here: a zero used to reach the engine and return an empty reply.
    if request.max_completion_tokens == Some(0) {
        return Err(invalid_request("max_completion_tokens must be at least 1"));
    }
    let tool_choice = parse_tool_choice(request.tool_choice.as_ref()).map_err(invalid_request)?;
    let tools = parse_chat_tools(request.tools.as_ref(), request.tool_choice.as_ref())
        .map_err(invalid_request)?;
    let response_format = parse_response_format(request.response_format.as_ref())
        .map_err(invalid_request)?;
    let constraint = resolve_request_constraint(&tools, &tool_choice, response_format)
        .map_err(invalid_request)?;
    let mut messages = Vec::with_capacity(request.messages.len());
    for message in &request.messages {
        messages.push(ChatMessage {
            role: message.role.clone(),
            content: extract_content_text(&message.content).map_err(invalid_request)?,
            reasoning_content: message.reasoning_content.clone(),
            name: message.name.clone(),
            tool_call_id: message.tool_call_id.clone(),
            tool_calls: parse_api_tool_calls(message.tool_calls.as_deref()).map_err(invalid_request)?,
        });
    }
    let max_tokens = request
        .max_completion_tokens
        .or(request.sampling.max_tokens)
        // Capped by the context window: an unbounded default let one chat
        // request reserve the whole context for a reply nobody asked for.
        .unwrap_or_else(|| DEFAULT_MAX_TOKENS.min(info.max_ctx));
    let params = request
        .sampling
        .to_gen(PromptKind::Chat, max_tokens)
        .map_err(invalid_request)?;
    validate_constrained_stop(&params.stop, constraint.as_ref()).map_err(invalid_request)?;
    let mut prepared = PreparedRequest::prepare_chat(
        &info.prepare,
        &messages,
        &tools,
        effort,
        &params,
        RequestSurface::ServeChat,
    )
    .map_err(prepare_http_error)?;
    if let Some(spec) = constraint {
        let preamble = if prepared.params.in_thinking {
            inkwell_sampler::fsm::ReasoningPreamble::Active
        } else {
            inkwell_sampler::fsm::ReasoningPreamble::Inactive
        };
        validate_constraint(info.prepare.kind, &spec, &info.prepare.special_tokens, preamble)
            .map_err(|err| invalid_request(err.to_string()))?;
        prepared.params.constraint = Some(spec);
    }
    Ok(PreparedChat {
        request: prepared,
        stream: request.stream,
        include_usage: request
            .stream_options
            .as_ref()
            .is_some_and(|options| options.include_usage),
    })
}

/// Answer `/v1/chat/completions`.
pub(super) fn handle_chat(stream: &mut TcpStream, body: &[u8], info: &ServerInfo) -> Result<(), String> {
    let prepared = match prepare_chat(body, info) {
        Ok(prepared) => prepared,
        Err(error) => return respond_error(stream, &error),
    };
    prepared.request.emit_eval_provenance_if_strict();
    let id = next_id("chatcmpl");
    let context = ReplyContext {
        id: &id,
        model: &info.model_id,
        created: unix_secs(),
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let (tx, rx) = mpsc::channel();
    let job = InferJob {
        prompt: PromptInput::Prepared {
            parts: prepared.request.parts,
            params: prepared.request.params,
            strict_eval: info.prepare.strict_eval,
        },
        cancel: Arc::clone(&cancel),
        reply: tx,
    };
    if let Err(error) = submit_job(info, job) {
        return respond_error(stream, &error);
    }
    if prepared.stream {
        stream_chat(stream, &context, prepared.include_usage, cancel, &rx);
        Ok(())
    } else {
        finish_chat(stream, &context, &cancel, &rx)
    }
}

/// A completion request that passed every check and is ready to queue.
#[derive(Debug)]
pub(super) struct PreparedCompletion {
    pub(super) request: PreparedRequest,
    pub(super) stream: bool,
}

/// Flatten the completion `prompt` field into a single string.
///
/// An array must hold exactly one prompt: silently answering the first of
/// several produced a reply to a question the client did not ask.
pub(super) fn extract_prompt(value: &Value) -> Result<String, HttpError> {
    let single = |value: &Value| match value {
        Value::String(s) if !s.is_empty() => Ok(s.clone()),
        Value::String(_) => Err(invalid_request("prompt must not be empty")),
        other => Err(invalid_request(format!(
            "prompt must be a string, got {}",
            json_type_name(other)
        ))),
    };
    if let Value::Array(items) = value {
        if items.len() != 1 {
            return Err(invalid_request(
                "only a single prompt is supported per request",
            ));
        }
        return items.first().map_or_else(
            || Err(invalid_request("prompt must not be empty")),
            single,
        );
    }
    single(value)
}

/// Parse, validate and translate a raw completion request body.
pub(super) fn prepare_completion(body: &[u8], info: &ServerInfo) -> Result<PreparedCompletion, HttpError> {
    let request: CompletionRequest = serde_json::from_slice(body)
        .map_err(|e| invalid_request(format!("invalid JSON: {e}")))?;
    let prompt = extract_prompt(&request.prompt)?;
    validate_model(request.model.as_deref(), &info.model_id)
        .map_err(|message| (404, "model_not_found", message))?;
    request.sampling.validate().map_err(invalid_request)?;
    let params = request
        .sampling
        .to_gen(
            PromptKind::Raw,
            request.sampling.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS),
        )
        .map_err(invalid_request)?;
    let prepared = PreparedRequest::prepare_raw(
        &info.prepare,
        prompt,
        &params,
        RequestSurface::ServeCompletion,
    )
    .map_err(prepare_http_error)?;
    Ok(PreparedCompletion {
        request: prepared,
        stream: request.stream,
    })
}

/// Answer `/v1/completions`.
pub(super) fn handle_completions(stream: &mut TcpStream, body: &[u8], info: &ServerInfo) -> Result<(), String> {
    let prepared = match prepare_completion(body, info) {
        Ok(prepared) => prepared,
        Err(error) => return respond_error(stream, &error),
    };
    prepared.request.emit_eval_provenance_if_strict();
    let id = next_id("cmpl");
    let context = ReplyContext {
        id: &id,
        model: &info.model_id,
        created: unix_secs(),
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let (tx, rx) = mpsc::channel();
    let job = InferJob {
        prompt: PromptInput::Prepared {
            parts: prepared.request.parts,
            params: prepared.request.params,
            strict_eval: info.prepare.strict_eval,
        },
        cancel: Arc::clone(&cancel),
        reply: tx,
    };
    if let Err(error) = submit_job(info, job) {
        return respond_error(stream, &error);
    }
    if prepared.stream {
        stream_completion(stream, &context, cancel, &rx);
        Ok(())
    } else {
        finish_completion(stream, &context, &cancel, &rx)
    }
}

/// Answer `/tokenize`.
pub(super) fn handle_tokenize(stream: &mut TcpStream, body: &[u8], info: &ServerInfo) -> Result<(), String> {
    // Reject before parsing: a multi-megabyte body would otherwise sit in the
    // single worker's queue and block real requests.
    if body.len() > MAX_TOKENIZE_BYTES {
        return write_error(
            stream,
            413,
            "payload_too_large",
            &format!(
                "tokenize request body is {} bytes; the limit is {MAX_TOKENIZE_BYTES}",
                body.len()
            ),
        );
    }
    let request: TokenizeRequest = match serde_json::from_slice(body) {
        Ok(request) => request,
        Err(error) => {
            return write_error(stream, 400, "invalid_request", &format!("invalid JSON: {error}"))
        }
    };
    // Exactly one text field: taking the first of several silently ignored the
    // ones that followed.
    let text = match (request.text, request.prompt) {
        (Some(text), None) | (None, Some(text)) => text,
        (None, None) => {
            return write_error(
                stream,
                400,
                "invalid_request",
                "tokenize requires a 'text' field",
            )
        }
        _ => {
            return write_error(
                stream,
                400,
                "invalid_request",
                "tokenize accepts only one of 'text' or 'prompt'",
            )
        }
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let (tx, rx) = mpsc::channel();
    let job = InferJob {
        prompt: PromptInput::Tokenize {
            text,
            special: request.add_special_tokens,
        },
        cancel: Arc::clone(&cancel),
        reply: tx,
    };
    if let Err(error) = submit_job(info, job) {
        return respond_error(stream, &error);
    }
    match await_tokens(&rx, TOKENIZE_TIMEOUT) {
        Ok(ids) => {
            let count = ids.len();
            write_json(stream, 200, &json!({ "ids": ids, "tokens": count, "length": count }))
        }
        Err(error) => {
            cancel.store(true, Ordering::Relaxed);
            respond_error(stream, &error)
        }
    }
}
