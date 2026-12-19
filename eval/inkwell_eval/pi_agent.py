"""Isolated Pi 1.10.0 coding-agent runner for the official evaluator.

Pi runs in its own bubblewrap namespace with only system read-only mounts and
per-episode directories.  A Unix relay socket mounted into that namespace is
bridged by socat to a fixed loopback port; the trusted host relay validates
every chat request and SSE response before forwarding it to the Inkwell server
behind ``ServerHandle.connect_http``.

The model/agent output is never executed.  Only the ``read`` and ``edit``
tools are enabled and monitored, and the final artifact is read directly from
``workspace/index.html`` with symlink and size checks.
"""

from __future__ import annotations

import errno
import hashlib
import http.client
import json
import math
import os
import re
import shutil
import signal
import socket
import socketserver
import stat
import subprocess
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any

from .protocol import ArtifactError, ServerHandle, parse_artifact

PI_BINARY = Path("/usr/bin/pi")
PI_EXPECTED_VERSION = "1.10.0"
BWRAP = Path("/usr/bin/bwrap")
SOCAT = Path("/usr/bin/socat")

PI_LOOPBACK_HOST = "127.0.0.1"
PI_LOOPBACK_PORT = 58002
PI_MOUNT_WORKSPACE = "/workspace"
PI_MOUNT_AGENT = "/pi-agent"
PI_MOUNT_RELAY = "/inkwell-relay"
RELAY_SOCKET_NAME = "bridge.sock"

ALLOWED_TOOLS = frozenset({"read", "edit"})
MAX_TURNS = 8

# Base memory/wire limits; they scale with max_output_bytes for larger tasks.
MAX_STDOUT_BYTES = 16 * 1024 * 1024
MAX_STDERR_BYTES = 256 * 1024
MAX_EVENT_LINE_BYTES = 4 * 1024 * 1024
MAX_REQUEST_BYTES = 4 * 1024 * 1024
MAX_SSE_BYTES = 16 * 1024 * 1024
MAX_SSE_LINE_BYTES = 4 * 1024 * 1024
MAX_HEALTH_BYTES = 64 * 1024
MAX_PROMPT_BYTES = 1024 * 1024
MAX_HTTP_IDLE_TIMEOUT_MS = 24 * 60 * 60 * 1000

_TOOL_CALL_ID_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.:-]{0,127}$")

FORBIDDEN_SAMPLING_KEYS = frozenset({
    "temperature", "top_p", "top_k", "min_p", "repeat_penalty",
    "presence_penalty", "frequency_penalty", "stop", "n", "best_of",
    "logit_bias", "logprobs", "top_logprobs", "typical_p", "tfs_z",
    "mirostat", "mirostat_tau", "mirostat_eta", "min_tokens",
})
REASONING_KEYS = frozenset({
    "reasoning_effort", "reasoning", "thinking", "enable_thinking",
    "chat_template_kwargs", "chat_template_args", "thinking_budget",
    "thinking_token_budget", "thinking_budget_tokens",
})
ALLOWED_REQUEST_KEYS = frozenset({
    "model", "messages", "stream", "stream_options", "max_completion_tokens",
    "max_tokens", "seed", "tools", "tool_choice", "store",
}) | REASONING_KEYS

PI_SYSTEM_PROMPT = (
    "You are a coding agent fixing the single self-contained file "
    "/workspace/index.html. Use the read tool to inspect files and the edit "
    "tool to apply changes. Only read or edit /workspace/index.html; do not "
    "touch other files. When the file satisfies the request, stop with a "
    "short confirmation."
)

_PI_LAUNCH_SCRIPT = (
    '/usr/bin/socat "TCP-LISTEN:{port},bind=127.0.0.1,reuseaddr,fork" '
    '"UNIX-CONNECT:/inkwell-relay/bridge.sock" 2>/dev/null &\n'
    "socat_pid=$!\n"
    "sleep 0.05\n"
    '"$@"\n'
    "status=$?\n"
    'kill "$socat_pid" 2>/dev/null\n'
    'wait "$socat_pid" 2>/dev/null\n'
    'exit "$status"\n'
)


class ChatContractError(Exception):
    """A chat request violated the trusted Pi relay contract."""

    def __init__(self, category: str, message: str):
        super().__init__(message)
        self.category = category
        self.message = message


@dataclass
class PiRunResult:
    status: str = "error"
    error: dict[str, Any] | None = None
    errors: list[dict[str, Any]] = field(default_factory=list)
    artifact: str | None = None
    artifact_sha256: str | None = None
    artifact_bytes: int = 0
    elapsed_ms: float = 0.0
    exit_code: int | None = None
    pi_version: str | None = None
    model: str | None = None
    turns: list[dict[str, Any]] = field(default_factory=list)
    tool_events: list[dict[str, Any]] = field(default_factory=list)
    assistant_messages: list[dict[str, Any]] = field(default_factory=list)
    requests: list[dict[str, Any]] = field(default_factory=list)
    stderr_excerpt: str | None = None
    stdout_bytes: int = 0
    stderr_bytes: int = 0
    finish_reason: str | None = None
    usage_reported: dict[str, Any] | None = None
    output_bytes: int = 0
    output_sha256: str | None = None
    stream_stats: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status == "ok" and self.error is None

    def __getitem__(self, key: str) -> Any:
        if key == "ok":
            return self.ok
        if not hasattr(self, key):
            raise KeyError(key)
        return getattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        if key == "ok":
            return self.ok
        return getattr(self, key, default)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["ok"] = self.ok
        return data

    def receipt_dict(self) -> dict[str, Any]:
        return self.to_dict()


def _limits(max_output_bytes: int) -> dict[str, int]:
    return {
        "stdout": max(MAX_STDOUT_BYTES, 8 * max_output_bytes),
        "stderr": max(MAX_STDERR_BYTES, 2 * max_output_bytes),
        "event_line": max(MAX_EVENT_LINE_BYTES, 4 * max_output_bytes),
        "request": max(MAX_REQUEST_BYTES, 4 * max_output_bytes),
        "sse": max(MAX_SSE_BYTES, 8 * max_output_bytes),
        "sse_line": max(MAX_SSE_LINE_BYTES, 4 * max_output_bytes),
        "turns": MAX_TURNS,
    }


def _error(category: str, message: str, **extra: Any) -> dict[str, Any]:
    return {"category": category, "message": message, **extra}


def _timing_evidence(started: float | None, ended: float | None,
                     ttft_visible: float | None, last_visible: float | None) -> dict[str, Any]:
    if started is None:
        return {"elapsed_ms": None, "ttft_visible_ms": None, "last_visible_ms": None}
    end = ended if ended is not None else time.monotonic()
    return {
        "elapsed_ms": round(max(0.0, (end - started) * 1000.0), 3),
        "ttft_visible_ms": (
            round(max(0.0, (ttft_visible - started) * 1000.0), 3)
            if ttft_visible is not None else None
        ),
        "last_visible_ms": (
            round(max(0.0, (last_visible - started) * 1000.0), 3)
            if last_visible is not None else None
        ),
    }


def _add_error(result: PiRunResult, category: str, message: str, **extra: Any) -> dict[str, Any]:
    err = _error(category, message, **extra)
    if result.error is None:
        result.error = err
    result.errors.append(err)
    return err


def _maybe_add_error(result: PiRunResult, err: dict[str, Any] | None) -> None:
    if err is None:
        return
    if result.error is None:
        result.error = err
    result.errors.append(err)


def _require_tool_call_id(value: Any, where: str) -> str:
    if type(value) is not str or _TOOL_CALL_ID_RE.fullmatch(value) is None:
        raise ChatContractError(
            "malformed_tool_call", f"{where} has malformed tool call id {value!r}"
        )
    return value


def validate_chat_request(body: bytes, *, model: str, seed: int, max_tokens: int,
                          max_request_bytes: int | None = None) -> dict[str, Any]:
    """Validate one chat-completions body before forwarding it.

    Raises ``ChatContractError`` on any cap/seed/reasoning/sampling/tool
    contract violation; returns evidence fields on success.
    """
    limit = MAX_REQUEST_BYTES if max_request_bytes is None else int(max_request_bytes)
    if len(body) == 0:
        raise ChatContractError("chat_contract", "chat request body is empty")
    if len(body) > limit:
        raise ChatContractError("too_large", f"chat request body is {len(body)} bytes, limit is {limit}")
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ChatContractError("invalid_utf8", f"chat request is not valid UTF-8: {exc}") from exc
    try:
        request = json.loads(text)
    except ValueError as exc:
        raise ChatContractError("invalid_json", f"chat request is not valid JSON: {exc}") from exc
    if not isinstance(request, dict):
        raise ChatContractError("invalid_json", "chat request must be a JSON object")

    requested_model = request.get("model")
    if requested_model != model:
        raise ChatContractError(
            "chat_contract", f"chat request model {requested_model!r} does not match {model!r}"
        )

    overrides = sorted(key for key in FORBIDDEN_SAMPLING_KEYS if key in request)
    if overrides:
        raise ChatContractError(
            "chat_contract", f"sampling override fields are not allowed: {', '.join(overrides)}"
        )
    reasoning = sorted(key for key in REASONING_KEYS if key in request and request[key] is not None)
    if reasoning:
        raise ChatContractError(
            "chat_contract", f"reasoning effort overrides are not allowed: {', '.join(reasoning)}"
        )

    cap_fields = [key for key in ("max_completion_tokens", "max_tokens") if key in request]
    if len(cap_fields) != 1:
        raise ChatContractError(
            "chat_contract",
            "chat request must carry exactly one of max_completion_tokens or max_tokens",
        )
    cap_field = cap_fields[0]
    cap_value = request[cap_field]
    if type(cap_value) is not int or cap_value != max_tokens:
        raise ChatContractError(
            "chat_contract",
            f"chat request {cap_field} must be integer {max_tokens}, got {cap_value!r}",
        )

    request_seed = request.get("seed")
    if type(request_seed) is not int or request_seed != seed:
        raise ChatContractError(
            "chat_contract", f"chat request seed must be integer {seed}, got {request_seed!r}"
        )

    if request.get("stream") is not True:
        raise ChatContractError("chat_contract", "chat request must request streaming")
    stream_options = request.get("stream_options")
    if not isinstance(stream_options, dict) or stream_options.get("include_usage") is not True:
        raise ChatContractError(
            "chat_contract", "chat request must set stream_options.include_usage=true"
        )

    messages = request.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ChatContractError("chat_contract", "chat request messages must be a non-empty list")
    roles: list[str] = []
    assistant_tool_calls: list[dict[str, Any]] = []
    tool_call_associations: list[dict[str, Any]] = []
    assistant_seen: dict[str, tuple[int, str]] = {}
    tool_result_seen: set[str] = set()
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or not isinstance(message.get("role"), str):
            raise ChatContractError(
                "chat_contract", f"chat request message {index} has no string role"
            )
        role = message["role"]
        roles.append(role)
        if role == "assistant" and message.get("tool_calls") is not None:
            calls = message["tool_calls"]
            if not isinstance(calls, list):
                raise ChatContractError(
                    "malformed_tool_call",
                    f"assistant message {index} tool_calls must be a list",
                )
            for call_index, call in enumerate(calls):
                where = f"assistant message {index} tool_calls[{call_index}]"
                if not isinstance(call, dict):
                    raise ChatContractError("malformed_tool_call", f"{where} must be an object")
                if "type" in call and call.get("type") not in (None, "function"):
                    raise ChatContractError(
                        "malformed_tool_call", f"{where} type {call.get('type')!r} is not function"
                    )
                call_id = _require_tool_call_id(call.get("id"), where)
                function = call.get("function")
                if not isinstance(function, dict):
                    raise ChatContractError(
                        "malformed_tool_call", f"{where} has no function object"
                    )
                name = function.get("name")
                if type(name) is not str:
                    raise ChatContractError(
                        "malformed_tool_call", f"{where} function name is not a string"
                    )
                if name not in ALLOWED_TOOLS:
                    raise ChatContractError(
                        "disallowed_tool", f"{where} function name {name!r} is not read/edit"
                    )
                arguments = function.get("arguments")
                if type(arguments) is not str:
                    raise ChatContractError(
                        "malformed_tool_call",
                        f"{where} function arguments must be a JSON string",
                    )
                if call_id in assistant_seen:
                    raise ChatContractError(
                        "malformed_tool_call", f"duplicate assistant tool call id {call_id!r}"
                    )
                assistant_seen[call_id] = (index, name)
                assistant_tool_calls.append(
                    {"message_index": index, "id": call_id, "name": name}
                )
        elif role == "tool":
            where = f"tool message {index}"
            call_id = _require_tool_call_id(message.get("tool_call_id"), where)
            if call_id not in assistant_seen:
                raise ChatContractError(
                    "malformed_tool_call",
                    f"{where} tool_call_id {call_id!r} does not match a preceding assistant tool call",
                )
            if call_id in tool_result_seen:
                raise ChatContractError(
                    "malformed_tool_call", f"duplicate tool message for tool_call_id {call_id!r}"
                )
            tool_result_seen.add(call_id)
            assistant_index, name = assistant_seen[call_id]
            tool_call_associations.append({
                "message_index": index,
                "tool_call_id": call_id,
                "assistant_message_index": assistant_index,
                "name": name,
            })

    tool_names: list[str] = []
    tools = request.get("tools")
    if tools is not None:
        if not isinstance(tools, list):
            raise ChatContractError("chat_contract", "chat request tools must be a list")
        for index, tool in enumerate(tools):
            function = tool.get("function") if isinstance(tool, dict) else None
            if not isinstance(function, dict):
                function = tool
            name = function.get("name") if isinstance(function, dict) else None
            if not isinstance(name, str) or name not in ALLOWED_TOOLS:
                raise ChatContractError(
                    "disallowed_tool", f"chat request tool {index} name {name!r} is not read/edit"
                )
            tool_names.append(name)

    unknown = sorted(key for key in request if key not in ALLOWED_REQUEST_KEYS)
    if unknown:
        raise ChatContractError(
            "chat_contract", f"unsupported chat request fields: {', '.join(unknown)}"
        )

    return {
        "model": requested_model,
        "cap_field": cap_field,
        "cap_value": cap_value,
        "seed": request_seed,
        "reasoning_effort": request.get("reasoning_effort"),
        "sampling_overrides": [],
        "stream": True,
        "include_usage": True,
        "messages_count": len(messages),
        "roles": roles,
        "assistant_tool_calls": assistant_tool_calls,
        "tool_call_associations": tool_call_associations,
        "tool_names": tool_names,
        "request_bytes": len(body),
    }


def _apply_sse_tool_call_delta(entry: Any, entry_position: int,
                               states: dict[int, dict[str, Any]]) -> None:
    """Validate one streamed tool_calls delta entry and track its id/name."""
    where = f"SSE tool_calls[{entry_position}]"
    if not isinstance(entry, dict):
        raise ChatContractError("malformed_tool_call", f"{where} must be an object")
    index = entry.get("index")
    if type(index) is not int or index < 0 or index > 1024:
        raise ChatContractError(
            "malformed_tool_call", f"{where} has malformed index {index!r}"
        )
    if "type" in entry and entry.get("type") not in (None, "function"):
        raise ChatContractError(
            "malformed_tool_call", f"{where} type {entry.get('type')!r} is not function"
        )
    function = entry.get("function")
    if not isinstance(function, dict):
        raise ChatContractError("malformed_tool_call", f"{where} has no function object")
    if "id" not in entry and "name" not in function and "arguments" not in function:
        raise ChatContractError("malformed_tool_call", f"{where} is an empty tool call delta")
    call_id: str | None = None
    if "id" in entry:
        call_id = _require_tool_call_id(entry["id"], where)
    name: str | None = None
    if "name" in function:
        raw_name = function["name"]
        if type(raw_name) is not str:
            raise ChatContractError(
                "malformed_tool_call", f"{where} function name is not a string"
            )
        if raw_name not in ALLOWED_TOOLS:
            raise ChatContractError(
                "disallowed_tool", f"{where} function name {raw_name!r} is not read/edit"
            )
        name = raw_name
    if "arguments" in function and type(function["arguments"]) is not str:
        raise ChatContractError(
            "malformed_tool_call", f"{where} function arguments fragment is not a string"
        )
    existing = states.get(index)
    current_id = existing.get("id") if existing is not None else None
    current_name = existing.get("name") if existing is not None else None
    if call_id is not None:
        if current_id is not None and current_id != call_id:
            raise ChatContractError(
                "malformed_tool_call",
                f"SSE tool call index {index} changed id {current_id!r} -> {call_id!r}",
            )
        for other_index, other in states.items():
            if other_index != index and other.get("id") == call_id:
                raise ChatContractError(
                    "malformed_tool_call", f"duplicate SSE tool call id {call_id!r}"
                )
    if name is not None and current_name is not None and current_name != name:
        raise ChatContractError(
            "malformed_tool_call",
            f"SSE tool call index {index} changed name {current_name!r} -> {name!r}",
        )
    final_id = call_id if call_id is not None else current_id
    final_name = name if name is not None else current_name
    if final_id is None or final_name is None:
        raise ChatContractError(
            "malformed_tool_call",
            f"SSE tool call index {index} is missing a valid id or function name",
        )
    if existing is None:
        states[index] = {"index": index, "id": final_id, "name": final_name}
    else:
        existing["id"] = final_id
        existing["name"] = final_name


def _validate_usage(usage: Any, max_tokens: int) -> dict[str, Any] | None:
    if not isinstance(usage, dict):
        return None
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    total = usage.get("total_tokens")
    if not all(type(value) is int and value >= 0 for value in (prompt, completion, total)):
        return None
    if total != prompt + completion:
        return None
    if completion > max_tokens:
        return None
    return usage


class _RelayBridge:
    """Host-side trusted relay state and forwarding logic."""

    def __init__(self, handle: ServerHandle, *, model: str, seed: int, max_tokens: int,
                 limits: dict[str, int], deadline: float) -> None:
        self.handle = handle
        self.model = model
        self.seed = seed
        self.max_tokens = max_tokens
        self.limits = limits
        self.deadline = deadline
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.requests: list[dict[str, Any]] = []
        self.errors: list[dict[str, Any]] = []
        self.fatal_error: dict[str, Any] | None = None
        self.active = 0
        self.closing = False
        self._sockets: set[socket.socket] = set()

    def _fail(self, category: str, message: str, **extra: Any) -> dict[str, Any]:
        err = _error(category, message, **extra)
        with self.cond:
            self.errors.append(err)
            if self.fatal_error is None:
                self.fatal_error = err
            self.cond.notify_all()
        return err

    def fatal(self) -> dict[str, Any] | None:
        with self.lock:
            return self.fatal_error

    def begin_request(self) -> None:
        with self.cond:
            self.active += 1

    def end_request(self) -> None:
        with self.cond:
            self.active = max(0, self.active - 1)
            self.cond.notify_all()

    def begin_close(self) -> None:
        with self.cond:
            self.closing = True
            self.cond.notify_all()

    def wait_idle(self, timeout: float) -> None:
        end = time.monotonic() + max(0.0, timeout)
        with self.cond:
            while self.active > 0:
                remaining = end - time.monotonic()
                if remaining <= 0:
                    return
                self.cond.wait(remaining)

    def track_socket(self, sock: socket.socket | None) -> None:
        if sock is None:
            return
        with self.lock:
            self._sockets.add(sock)

    def untrack_socket(self, sock: socket.socket | None) -> None:
        if sock is None:
            return
        with self.lock:
            self._sockets.discard(sock)

    def abort_connections(self) -> None:
        with self.lock:
            sockets = list(self._sockets)
        for sock in sockets:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass

    def append_request(self, record: dict[str, Any]) -> None:
        with self.lock:
            record["index"] = len(self.requests)
            self.requests.append(record)

    def update_request(self, record: dict[str, Any], **values: Any) -> None:
        with self.lock:
            record.update(values)

    def snapshot_requests(self) -> list[dict[str, Any]]:
        with self.lock:
            return [dict(item) for item in self.requests]

    def snapshot_errors(self) -> list[dict[str, Any]]:
        with self.lock:
            return [dict(item) for item in self.errors]

    # ---- HTTP handler entry -------------------------------------------------

    def service(self, handler: BaseHTTPRequestHandler) -> None:
        path = handler.path
        if handler.command != "POST":
            self._fail("chat_contract", f"unsupported relay method {handler.command} {path}")
            _send_json(handler, 405, {"error": {"message": "POST only", "code": "method_not_allowed"}})
            return
        if path != "/v1/chat/completions":
            self._fail("chat_contract", f"unsupported relay path {path}")
            _send_json(handler, 404, {"error": {"message": "unknown endpoint", "code": "not_found"}})
            return

        record: dict[str, Any] = {"path": path, "errors": []}
        self.append_request(record)
        with self.lock:
            attempt = len(self.requests)
        if attempt > self.limits["turns"]:
            message = f"Pi exceeded the {self.limits['turns']} turn/request limit"
            self.update_request(record, error=_error("too_many_turns", message))
            self._fail("too_many_turns", message)
            _send_json(handler, 429, {"error": {"message": message, "code": "too_many_turns"}})
            return

        content_length = handler.headers.get("Content-Length")
        try:
            length = int(content_length) if content_length is not None else -1
        except ValueError:
            length = -1
        if length < 0:
            err = _error("chat_contract", "chat request is missing a valid Content-Length")
            self.update_request(record, error=err)
            self._fail("chat_contract", err["message"])
            _send_json(handler, 400, {"error": {"message": err["message"], "code": "invalid_request"}})
            return
        if length > self.limits["request"]:
            message = f"chat request body is {length} bytes, limit is {self.limits['request']}"
            err = _error("too_large", message)
            self.update_request(record, error=err)
            self._fail("too_large", message)
            _send_json(handler, 413, {"error": {"message": message, "code": "too_large"}})
            return
        try:
            body = handler.rfile.read(length)
        except OSError as exc:
            self.update_request(record, error=_error("connection_error", str(exc)))
            self._fail("connection_error", f"could not read chat request: {exc}")
            return
        if len(body) != length:
            message = f"truncated chat request body: {len(body)} of {length} bytes"
            err = _error("chat_contract", message)
            self.update_request(record, error=err)
            self._fail("chat_contract", message)
            _send_json(handler, 400, {"error": {"message": message, "code": "invalid_request"}})
            return
        try:
            evidence = validate_chat_request(
                body, model=self.model, seed=self.seed, max_tokens=self.max_tokens,
                max_request_bytes=self.limits["request"],
            )
        except ChatContractError as exc:
            err = _error(exc.category, exc.message)
            self.update_request(record, error=err, request_bytes=len(body))
            self._fail(exc.category, exc.message)
            _send_json(handler, 400, {"error": {"message": exc.message, "code": exc.category}})
            return
        self.update_request(record, request=evidence, request_bytes=len(body))

        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            err = _error("timeout", "relay deadline exceeded before forwarding chat request")
            self.update_request(record, error=err)
            self._fail("timeout", err["message"])
            _send_json(handler, 504, {"error": {"message": err["message"], "code": "timeout"}})
            return

        conn: http.client.HTTPConnection | None = None
        sock: socket.socket | None = None
        headers_sent = False
        upstream_started: float | None = None
        done_at: float | None = None
        ttft_visible_at: float | None = None
        last_visible_at: float | None = None
        try:
            conn = self.handle.connect_http(timeout=max(0.001, remaining))
            upstream_started = time.monotonic()
            conn.connect()
            sock = getattr(conn, "sock", None)
            self.track_socket(sock)
            conn.request(
                "POST", path, body=body,
                headers={"Content-Type": "application/json", "Accept": "text/event-stream",
                         "Connection": "close"},
            )
            resp = conn.getresponse()
            status = resp.status
            ctype = resp.getheader("Content-Type") or ""
            if status != 200:
                raw = resp.read(64 * 1024)
                message = raw.decode("utf-8", errors="replace")[:1500]
                err = _error("chat_http_error", f"upstream returned HTTP {status}: {message}",
                             status=status)
                self.update_request(
                    record,
                    response={
                        "status": status, "content_type": ctype,
                        **_timing_evidence(upstream_started, None, None, None),
                    },
                    error=err,
                )
                self._fail(err["category"], err["message"], status=status)
                _send_json(handler, 502, {"error": {"message": err["message"], "code": "upstream_error"}})
                return
            if "text/event-stream" not in ctype.lower():
                message = f"upstream Content-Type is {ctype!r}, expected text/event-stream"
                err = _error("stream_error", message)
                self.update_request(
                    record,
                    response={
                        "status": status, "content_type": ctype,
                        **_timing_evidence(upstream_started, None, None, None),
                    },
                    error=err,
                )
                self._fail("stream_error", message)
                _send_json(handler, 502, {"error": {"message": message, "code": "stream_error"}})
                return

            handler.send_response(200)
            handler.send_header("Content-Type", "text/event-stream")
            handler.send_header("Cache-Control", "no-cache")
            handler.send_header("Connection", "close")
            handler.end_headers()
            headers_sent = True

            wire_bytes = 0
            content_bytes = 0
            reasoning_bytes = 0
            sse_events = 0
            done = False
            finish_reason: str | None = None
            usage: dict[str, Any] | None = None
            stream_error: dict[str, Any] | None = None
            client_error: str | None = None
            tool_call_states: dict[int, dict[str, Any]] = {}

            while True:
                if time.monotonic() >= self.deadline:
                    stream_error = _error("timeout", "relay deadline exceeded during SSE stream")
                    break
                line = resp.readline(self.limits["sse_line"] + 1)
                if not line:
                    break
                if len(line) > self.limits["sse_line"]:
                    stream_error = _error("too_large", "SSE line exceeded the relay limit")
                    break
                if line and not line.endswith(b"\n"):
                    stream_error = _error("stream_error", "SSE stream ended inside a line")
                    break
                wire_bytes += len(line)
                if wire_bytes > self.limits["sse"]:
                    stream_error = _error(
                        "too_large", f"SSE response exceeded {self.limits['sse']} bytes"
                    )
                    break
                try:
                    text = line.decode("utf-8")
                except UnicodeDecodeError as exc:
                    stream_error = _error("invalid_utf8", f"SSE line is not valid UTF-8: {exc}")
                    break
                stripped = text.strip()
                if stripped:
                    if stripped.startswith(":"):
                        pass
                    elif stripped.startswith("data:"):
                        data_text = stripped[5:].strip()
                        if data_text == "[DONE]":
                            if done:
                                stream_error = _error("stream_error", "duplicate [DONE] sentinel")
                                break
                            done = True
                            done_at = time.monotonic()
                        else:
                            if done:
                                stream_error = _error("stream_error", "SSE data after [DONE]")
                                break
                            try:
                                event = json.loads(data_text)
                            except ValueError as exc:
                                stream_error = _error("stream_error", f"invalid SSE JSON: {exc}")
                                break
                            if not isinstance(event, dict):
                                stream_error = _error("stream_error", "SSE event is not an object")
                                break
                            if event.get("error") is not None:
                                err_obj = event.get("error")
                                if isinstance(err_obj, dict):
                                    msg = str(err_obj.get("message", "stream error"))[:1500]
                                    code = err_obj.get("code")
                                else:
                                    msg = str(err_obj)[:1500]
                                    code = None
                                stream_error = _error("stream_error", msg, code=code)
                                break
                            sse_events += 1
                            raw_usage = event.get("usage")
                            if raw_usage is not None:
                                checked = _validate_usage(raw_usage, self.max_tokens)
                                if checked is None:
                                    stream_error = _error(
                                        "chat_contract",
                                        "SSE usage is missing integer token counts, total mismatch, "
                                        "or exceeds the max_tokens cap",
                                    )
                                    break
                                usage = dict(checked)
                            choices = event.get("choices")
                            if choices is not None and not isinstance(choices, list):
                                stream_error = _error(
                                    "stream_error", "SSE choices is not an array"
                                )
                                break
                            if isinstance(choices, list):
                                try:
                                    for choice in choices:
                                        if not isinstance(choice, dict):
                                            raise ChatContractError(
                                                "stream_error", "SSE choice is not an object"
                                            )
                                        reason = choice.get("finish_reason")
                                        if reason is not None:
                                            if not isinstance(reason, str):
                                                raise ChatContractError(
                                                    "stream_error", "finish_reason is not a string"
                                                )
                                            finish_reason = reason
                                        delta = choice.get("delta")
                                        if delta is not None and not isinstance(delta, dict):
                                            raise ChatContractError(
                                                "stream_error", "SSE choice delta is not an object"
                                            )
                                        if isinstance(delta, dict):
                                            content = delta.get("content")
                                            if content is not None and not isinstance(content, str):
                                                raise ChatContractError(
                                                    "stream_error", "SSE content delta is not a string"
                                                )
                                            if isinstance(content, str):
                                                content_bytes += len(content.encode("utf-8"))
                                                if content.strip():
                                                    visible_at = time.monotonic()
                                                    if ttft_visible_at is None:
                                                        ttft_visible_at = visible_at
                                                    last_visible_at = visible_at
                                            reasoning = delta.get("reasoning_content")
                                            if reasoning is not None and not isinstance(reasoning, str):
                                                raise ChatContractError(
                                                    "stream_error",
                                                    "SSE reasoning_content delta is not a string",
                                                )
                                            if isinstance(reasoning, str):
                                                reasoning_bytes += len(reasoning.encode("utf-8"))
                                            raw_calls = delta.get("tool_calls")
                                            if raw_calls is not None:
                                                if not isinstance(raw_calls, list):
                                                    raise ChatContractError(
                                                        "malformed_tool_call",
                                                        "SSE delta.tool_calls is not an array",
                                                    )
                                                for call_position, entry in enumerate(raw_calls):
                                                    _apply_sse_tool_call_delta(
                                                        entry, call_position, tool_call_states
                                                    )
                                except ChatContractError as exc:
                                    stream_error = _error(exc.category, exc.message)
                                    break
                    else:
                        stream_error = _error("stream_error", f"unsupported SSE line: {stripped[:80]!r}")
                        break
                if stream_error is not None:
                    break
                try:
                    handler.wfile.write(line)
                    handler.wfile.flush()
                except OSError as exc:
                    client_error = str(exc)
                    break
                if done:
                    break

            response_tool_calls = [
                {"index": item["index"], "id": item["id"], "name": item["name"]}
                for _, item in sorted(tool_call_states.items())
            ]
            if stream_error is None:
                if not done:
                    stream_error = _error("stream_error", "SSE stream ended without [DONE]")
                elif finish_reason is None:
                    stream_error = _error("stream_error", "SSE stream ended without finish_reason")
                elif usage is None:
                    stream_error = _error("stream_error", "SSE stream ended without usage")
                elif response_tool_calls and finish_reason != "tool_calls":
                    stream_error = _error(
                        "malformed_tool_call",
                        f"SSE streamed tool calls with unexpected finish_reason {finish_reason!r}",
                    )

            response_evidence = {
                "status": 200,
                "content_type": ctype,
                "wire_bytes": wire_bytes,
                "content_bytes": content_bytes,
                "reasoning_bytes": reasoning_bytes,
                "sse_events": sse_events,
                "done_sentinel": done,
                "finish_reason": finish_reason,
                "usage": usage,
                "tool_calls": response_tool_calls,
                "terminal_ok": stream_error is None,
                **_timing_evidence(
                    upstream_started, done_at, ttft_visible_at, last_visible_at
                ),
            }
            if client_error is not None:
                response_evidence["client_error"] = client_error[-500:]
            if stream_error is not None:
                response_evidence["error"] = stream_error
                self.update_request(record, response=response_evidence, error=stream_error)
                self._fail(stream_error["category"], stream_error["message"])
            else:
                self.update_request(record, response=response_evidence)
        except TimeoutError as exc:
            err = _error("timeout", f"upstream chat request timed out: {exc}")
            self.update_request(record, error=err)
            self._fail("timeout", err["message"])
            if not headers_sent:
                _send_json(handler, 504, {"error": {"message": err["message"], "code": "timeout"}})
        except (OSError, http.client.HTTPException) as exc:
            category = "timeout" if time.monotonic() >= self.deadline else "connection_error"
            err = _error(category, f"upstream chat request failed: {exc}")
            self.update_request(record, error=err)
            self._fail(category, err["message"])
            if not headers_sent:
                _send_json(handler, 502, {"error": {"message": err["message"], "code": "upstream_error"}})
        except Exception as exc:  # fail closed without leaking handler thread crashes
            err = _error("internal_error", f"relay handler failed: {type(exc).__name__}: {exc}")
            self.update_request(record, error=err)
            self._fail("internal_error", err["message"])
            if not headers_sent:
                try:
                    _send_json(handler, 500, {"error": {"message": err["message"], "code": "internal_error"}})
                except OSError:
                    pass
        finally:
            self.untrack_socket(sock)
            if conn is not None:
                try:
                    conn.close()
                except OSError:
                    pass


def _send_json(handler: BaseHTTPRequestHandler, status: int, obj: dict[str, Any]) -> None:
    body = json.dumps(obj).encode("utf-8")
    try:
        handler.send_response(status)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(body)))
        handler.send_header("Connection", "close")
        handler.end_headers()
        handler.wfile.write(body)
        handler.wfile.flush()
    except OSError:
        pass


class _RelayHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def setup(self) -> None:
        super().setup()
        try:
            self.connection.settimeout(10.0)
        except OSError:
            pass

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:  # noqa: N802
        bridge: _RelayBridge = self.server.bridge  # type: ignore[attr-defined]
        bridge.begin_request()
        try:
            bridge.service(self)
        finally:
            bridge.end_request()

    def do_GET(self) -> None:  # noqa: N802
        bridge: _RelayBridge = self.server.bridge  # type: ignore[attr-defined]
        bridge.begin_request()
        try:
            bridge.service(self)
        finally:
            bridge.end_request()

    def _other(self) -> None:
        self.do_POST()

    do_PUT = do_DELETE = do_PATCH = do_OPTIONS = do_HEAD = _other


class _ThreadingUnixHTTPServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, path: str, handler: type[BaseHTTPRequestHandler],
                 bridge: _RelayBridge) -> None:
        self.bridge = bridge
        super().__init__(path, handler)
        self.server_name = "localhost"
        self.server_port = 0


class _EventState:
    """Parses Pi JSONL output and records bounded evidence."""

    def __init__(self, started: float, limits: dict[str, int]) -> None:
        self.started = started
        self.limits = limits
        self.lock = threading.Lock()
        self.stdout_total = 0
        self.stderr_total = 0
        self.stderr_tail = bytearray()
        self.error: dict[str, Any] | None = None
        self.errors: list[dict[str, Any]] = []
        self.session: dict[str, Any] | None = None
        self.turns: list[dict[str, Any]] = []
        self.tool_events: list[dict[str, Any]] = []
        self.pending_tools: dict[str, dict[str, Any]] = {}
        self.assistant_messages: list[dict[str, Any]] = []
        self.settled_aborted = False
        self.retry_final_error: str | None = None

    def _ms(self, now: float) -> float:
        return round((now - self.started) * 1000.0, 3)

    def fail(self, category: str, message: str, **extra: Any) -> dict[str, Any]:
        with self.lock:
            return self._fail_locked(category, message, **extra)

    def _fail_locked(self, category: str, message: str, **extra: Any) -> dict[str, Any]:
        err = _error(category, message, **extra)
        self.errors.append(err)
        if self.error is None:
            self.error = err
        return err

    def add_stdout(self, size: int) -> bool:
        with self.lock:
            self.stdout_total += size
            if self.stdout_total > self.limits["stdout"]:
                self._fail_locked(
                    "too_large",
                    f"Pi stdout exceeded {self.limits['stdout']} bytes",
                )
                return False
            return True

    def add_stderr(self, chunk: bytes) -> bool:
        with self.lock:
            self.stderr_total += len(chunk)
            self.stderr_tail.extend(chunk)
            if len(self.stderr_tail) > self.limits["stderr"]:
                del self.stderr_tail[: len(self.stderr_tail) - self.limits["stderr"]]
            if self.stderr_total > self.limits["stderr"]:
                self._fail_locked(
                    "too_large",
                    f"Pi stderr exceeded {self.limits['stderr']} bytes",
                )
                return False
            return True

    def process_event(self, event: dict[str, Any], now: float) -> None:
        etype = event.get("type")
        if not isinstance(etype, str):
            self.fail("pi_protocol", "Pi event has no string type")
            return
        if etype == "session":
            with self.lock:
                self.session = {
                    "id": event.get("id") if isinstance(event.get("id"), str) else None,
                    "cwd": event.get("cwd") if isinstance(event.get("cwd"), str) else None,
                }
            return
        if etype == "turn_start":
            with self.lock:
                if len(self.turns) >= self.limits["turns"]:
                    self._fail_locked(
                        "too_many_turns",
                        f"Pi exceeded the {self.limits['turns']} turn limit",
                    )
                    return
                self.turns.append({
                    "index": len(self.turns),
                    "started_ms": self._ms(now),
                    "ended_ms": None,
                    "assistant": None,
                    "tools": [],
                })
            return
        if etype == "turn_end":
            with self.lock:
                if self.turns and self.turns[-1].get("ended_ms") is None:
                    self.turns[-1]["ended_ms"] = self._ms(now)
            return
        if etype == "message_end":
            message = event.get("message")
            if not isinstance(message, dict):
                self.fail("pi_protocol", "message_end has no message object")
                return
            if message.get("role") == "assistant":
                summary = _assistant_summary(message)
                with self.lock:
                    if len(self.assistant_messages) > self.limits["turns"] * 4 + 4:
                        self._fail_locked("too_many_turns", "Pi produced too many assistant messages")
                        return
                    self.assistant_messages.append(summary)
                    if self.turns and self.turns[-1].get("assistant") is None:
                        self.turns[-1]["assistant"] = summary
            return
        if etype in ("tool_execution_start", "tool_execution_update", "tool_execution_end"):
            tool_name = event.get("toolName")
            if not isinstance(tool_name, str) or tool_name not in ALLOWED_TOOLS:
                self.fail(
                    "disallowed_tool",
                    f"Pi reported tool {tool_name!r}; only literal read/edit are allowed",
                    toolName=tool_name,
                )
                return
            if etype == "tool_execution_start":
                call_id = event.get("toolCallId")
                if not isinstance(call_id, str) or not call_id:
                    self.fail("pi_protocol", "tool_execution_start has no toolCallId")
                    return
                with self.lock:
                    self.pending_tools[call_id] = {
                        "toolName": tool_name,
                        "args": _tool_args_summary(event.get("args")),
                    }
                return
            if etype == "tool_execution_update":
                return
            call_id = event.get("toolCallId")
            if not isinstance(call_id, str) or not call_id:
                self.fail("pi_protocol", "tool_execution_end has no toolCallId")
                return
            is_error = event.get("isError")
            if type(is_error) is not bool:
                self.fail("pi_protocol", "tool_execution_end isError is not a boolean")
                return
            with self.lock:
                pending = self.pending_tools.pop(call_id, None)
                record: dict[str, Any] = {
                    "toolCallId": call_id,
                    "toolName": tool_name,
                    "isError": is_error,
                    "ended_ms": self._ms(now),
                }
                if pending is not None:
                    record["args"] = pending["args"]
                    record["started_toolName"] = pending["toolName"]
                self.tool_events.append(record)
                if self.turns:
                    self.turns[-1]["tools"].append(record)
            return
        if etype == "auto_retry_end":
            with self.lock:
                if event.get("success") is False:
                    self.retry_final_error = str(event.get("finalError") or "auto retry failed")
                else:
                    self.retry_final_error = None
            return
        if etype == "agent_settled":
            if event.get("aborted") is True:
                with self.lock:
                    self.settled_aborted = True
            return
        # Other documented JSON events are recorded only through their effect;
        # they never cause command execution or alter the sandbox.


def _assistant_summary(message: dict[str, Any]) -> dict[str, Any]:
    content = message.get("content")
    texts: list[str] = []
    content_types: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    if isinstance(content, str):
        texts.append(content)
        content_types.append("text")
    elif isinstance(content, list):
        for part in content:
            if not isinstance(part, dict):
                continue
            kind = str(part.get("type", ""))
            content_types.append(kind)
            if kind == "text" and isinstance(part.get("text"), str):
                texts.append(part["text"])
            elif kind == "toolCall":
                tool_calls.append({
                    "id": part.get("id") if isinstance(part.get("id"), str) else None,
                    "name": part.get("name") if isinstance(part.get("name"), str) else None,
                })
    full_text = "".join(texts)
    encoded = full_text.encode("utf-8", errors="replace")
    stop = message.get("stopReason")
    error_message = message.get("errorMessage")
    return {
        "stop_reason": stop if isinstance(stop, str) else None,
        "error_message": error_message if isinstance(error_message, str) else None,
        "content_types": content_types,
        "text_bytes": len(encoded),
        "text_sha256": hashlib.sha256(encoded).hexdigest() if encoded else None,
        "text_excerpt": full_text[:512] if full_text else None,
        "tool_calls": tool_calls,
    }


def _tool_args_summary(args: Any) -> dict[str, Any]:
    if not isinstance(args, dict):
        return {"type": type(args).__name__}
    summary: dict[str, Any] = {"keys": sorted(str(key) for key in args)}
    path = args.get("path")
    if isinstance(path, str):
        summary["path"] = path[:512]
    edits = args.get("edits")
    if isinstance(edits, list):
        summary["edit_count"] = len(edits)
    try:
        raw = json.dumps(args, ensure_ascii=False, sort_keys=True).encode("utf-8")
        summary["bytes"] = len(raw)
        summary["sha256"] = hashlib.sha256(raw).hexdigest()
    except (TypeError, ValueError):
        pass
    return summary


def _kill_process_group(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


def _parse_jsonl_line(state: _EventState, line: bytes, now: float) -> bool:
    if line.endswith(b"\r"):
        line = line[:-1]
    if not line.strip():
        return True
    try:
        text = line.decode("utf-8")
    except UnicodeDecodeError as exc:
        state.fail("invalid_utf8", f"Pi stdout line is not valid UTF-8: {exc}")
        return False
    try:
        event = json.loads(text)
    except ValueError as exc:
        state.fail("pi_protocol", f"Pi stdout is not strict JSONL: {exc}")
        return False
    if not isinstance(event, dict):
        state.fail("pi_protocol", "Pi stdout JSONL record is not an object")
        return False
    state.process_event(event, now)
    with state.lock:
        return state.error is None


def _read_stdout(pipe: Any, state: _EventState) -> None:
    fd = pipe.fileno()
    buffer = bytearray()
    try:
        while True:
            chunk = os.read(fd, 16384)
            if not chunk:
                break
            if not state.add_stdout(len(chunk)):
                return
            buffer.extend(chunk)
            while True:
                newline = buffer.find(b"\n")
                if newline < 0:
                    break
                line = bytes(buffer[:newline])
                del buffer[: newline + 1]
                if len(line) > state.limits["event_line"]:
                    state.fail("too_large", "Pi stdout JSONL line exceeded the limit")
                    return
                if not _parse_jsonl_line(state, line, time.monotonic()):
                    return
            if len(buffer) > state.limits["event_line"]:
                state.fail("too_large", "Pi stdout JSONL line exceeded the limit")
                return
        if buffer:
            if len(buffer) > state.limits["event_line"]:
                state.fail("too_large", "Pi stdout JSONL line exceeded the limit")
            else:
                _parse_jsonl_line(state, bytes(buffer), time.monotonic())
    except OSError:
        pass


def _read_stderr(pipe: Any, state: _EventState) -> None:
    fd = pipe.fileno()
    try:
        while True:
            chunk = os.read(fd, 16384)
            if not chunk:
                break
            if not state.add_stderr(chunk):
                return
    except OSError:
        pass


def _isolated_env(agent_dir: Path, tmp_dir: Path) -> dict[str, str]:
    return {
        "PATH": "/usr/bin:/bin",
        "HOME": str(agent_dir),
        "XDG_CONFIG_HOME": str(agent_dir / ".config"),
        "TMPDIR": str(tmp_dir),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PI_OFFLINE": "1",
        "PI_SKIP_VERSION_CHECK": "1",
        "NO_COLOR": "1",
    }


def _probe_pi_version(deadline: float, env: dict[str, str]) -> dict[str, Any] | None:
    binary = PI_BINARY
    if not binary.is_file() or not os.access(binary, os.X_OK):
        return _error("pi_unavailable", f"{binary} is missing or not executable")
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return _error("timeout", "Pi version probe exceeded the run timeout")
    try:
        proc = subprocess.Popen(
            [str(binary), "--version"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
            env=env,
            close_fds=True,
        )
    except OSError as exc:
        return _error("pi_unavailable", f"could not execute {binary}: {exc}")
    try:
        stdout, stderr = proc.communicate(timeout=max(0.001, remaining))
    except subprocess.TimeoutExpired:
        _kill_process_group(proc)
        try:
            proc.communicate(timeout=1)
        except (subprocess.TimeoutExpired, OSError):
            pass
        return _error("timeout", "Pi version probe exceeded the run timeout")
    if proc.returncode != 0:
        return _error(
            "pi_version",
            f"{binary} --version exited with code {proc.returncode}: "
            f"{stderr.decode('utf-8', errors='replace')[-500:]}",
        )
    try:
        stdout_text = stdout.decode("utf-8")
        stderr_text = stderr.decode("utf-8")
    except UnicodeDecodeError as exc:
        return _error("pi_version", f"Pi version output is not valid UTF-8: {exc}")
    if stdout_text != f"{PI_EXPECTED_VERSION}\n" or stderr_text != "":
        return _error(
            "pi_version",
            f"{binary} reported version {stdout_text.strip()!r} (stderr {stderr_text.strip()!r}); "
            f"expected exactly {PI_EXPECTED_VERSION!r}",
        )
    return None


def _probe_health(handle: ServerHandle, deadline: float) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return None, _error("timeout", "health probe exceeded the run timeout")
    conn: http.client.HTTPConnection | None = None
    try:
        conn = handle.connect_http(timeout=max(0.001, min(5.0, remaining)))
        conn.request("GET", "/health")
        resp = conn.getresponse()
        status = resp.status
        raw = resp.read(MAX_HEALTH_BYTES + 1)
        if status != 200:
            return None, _error("health_error", f"/health returned HTTP {status}")
        if len(raw) > MAX_HEALTH_BYTES:
            return None, _error("health_error", "/health response exceeded the limit")
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            return None, _error("health_error", f"/health response is not valid UTF-8 JSON: {exc}")
        if not isinstance(payload, dict):
            return None, _error("health_error", "/health response is not a JSON object")
        model = payload.get("model")
        if not isinstance(model, str) or not model:
            return None, _error("health_error", "/health response has no string model field")
        max_ctx = payload.get("max_ctx")
        if type(max_ctx) is not int or max_ctx <= 0:
            max_ctx = 8192
        return {"model": model, "max_ctx": max_ctx}, None
    except TimeoutError as exc:
        return None, _error("timeout", f"health probe timed out: {exc}")
    except (OSError, http.client.HTTPException) as exc:
        if time.monotonic() >= deadline:
            return None, _error("timeout", f"health probe timed out: {exc}")
        return None, _error("health_error", f"health probe failed: {exc}")
    finally:
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass


def _write_models_config(agent_dir: Path, model: str, max_ctx: int, max_tokens: int,
                         seed: int) -> None:
    config = {
        "providers": {
            "inkwell": {
                "baseUrl": f"http://{PI_LOOPBACK_HOST}:{PI_LOOPBACK_PORT}/v1",
                "api": "openai-completions",
                "apiKey": "local",
                "models": [{
                    "id": model,
                    "contextWindow": max_ctx,
                    "maxTokens": max_tokens,
                    "reasoning": False,
                    "samplingParams": {
                        "max_completion_tokens": max_tokens,
                        "seed": seed,
                    },
                    "compat": {
                        "supportsStore": False,
                        "supportsReasoningEffort": False,
                        "supportsDeveloperRole": False,
                        "supportsUsageInStreaming": True,
                        "maxTokensField": "max_completion_tokens",
                    },
                }],
            },
        },
    }
    path = agent_dir / "models.json"
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    try:
        os.chmod(path, 0o400)
    except OSError:
        pass


def _http_idle_timeout_ms(timeout: float) -> int:
    """Bound Pi's HTTP idle timeout by the episode deadline (not 300s default)."""
    try:
        value = int(math.ceil(float(timeout) * 1000.0))
    except (OverflowError, ValueError):
        value = MAX_HTTP_IDLE_TIMEOUT_MS
    return max(1000, min(value, MAX_HTTP_IDLE_TIMEOUT_MS))


def _write_settings_config(agent_dir: Path, timeout: float) -> int:
    idle_ms = _http_idle_timeout_ms(timeout)
    settings = {
        "transport": "sse",
        "httpIdleTimeoutMs": idle_ms,
        "retry": {
            "enabled": False,
            "maxRetries": 0,
            "provider": {
                "timeoutMs": idle_ms,
                "maxRetries": 0,
            },
        },
        "cacheWarming": "off",
    }
    path = agent_dir / "settings.json"
    path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    try:
        os.chmod(path, 0o400)
    except OSError:
        pass
    return idle_ms


def _pi_argv(model: str, prompt: str) -> list[str]:
    return [
        str(PI_BINARY),
        "--offline", "--no-approve", "--no-extensions", "--no-mcp",
        "--no-skills", "--no-prompt-templates", "--no-themes", "--no-context-files",
        "--no-session", "--agent-dir", PI_MOUNT_AGENT,
        "--provider", "inkwell", "--model", model, "--thinking", "off",
        "--tools", "read,edit", "--mode", "json", "-p",
        "--system-prompt", PI_SYSTEM_PROMPT, "--", prompt,
    ]


def _sandbox_env() -> dict[str, str]:
    return {
        "PATH": "/usr/bin:/bin",
        "HOME": PI_MOUNT_AGENT,
        "XDG_CONFIG_HOME": f"{PI_MOUNT_AGENT}/.config",
        "TMPDIR": "/tmp",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PI_OFFLINE": "1",
        "PI_SKIP_VERSION_CHECK": "1",
        "NO_COLOR": "1",
    }


def _bwrap_prefix(workspace: Path, agent_dir: Path, relay_dir: Path) -> list[str]:
    argv = [
        str(BWRAP), "--unshare-all", "--die-with-parent", "--new-session",
        "--clearenv",
    ]
    for key, value in _sandbox_env().items():
        argv += ["--setenv", key, value]
    for path in ("/usr", "/bin", "/lib", "/lib64"):
        argv += ["--ro-bind", path, path]
    argv += [
        "--proc", "/proc",
        "--dev", "/dev",
        "--tmpfs", "/tmp",
        "--bind", str(workspace), PI_MOUNT_WORKSPACE,
        "--bind", str(agent_dir), PI_MOUNT_AGENT,
        "--ro-bind", str(relay_dir), PI_MOUNT_RELAY,
        "--chdir", PI_MOUNT_WORKSPACE,
    ]
    return argv


def _bwrap_command(workspace: Path, agent_dir: Path, relay_dir: Path,
                   inner_argv: list[str]) -> list[str]:
    return [*_bwrap_prefix(workspace, agent_dir, relay_dir), "--", *inner_argv]


def _check_sandbox_binaries() -> dict[str, Any] | None:
    if not BWRAP.is_file() or not os.access(BWRAP, os.X_OK):
        return _error("sandbox_unavailable", f"{BWRAP} is missing or not executable")
    if not SOCAT.is_file() or not os.access(SOCAT, os.X_OK):
        return _error("sandbox_unavailable", f"{SOCAT} is missing or not executable")
    for path in ("/usr", "/bin", "/lib", "/lib64"):
        if not Path(path).exists():
            return _error("sandbox_unavailable", f"required system path {path} is missing")
    return None


def _assistant_outcome(state: _EventState) -> dict[str, Any] | None:
    with state.lock:
        if state.settled_aborted:
            return _error("aborted", "Pi reported an aborted run")
        messages = list(state.assistant_messages)
        retry_error = state.retry_final_error
    if not messages:
        return _error("pi_protocol", "Pi produced no assistant message")
    last = messages[-1]
    stop = last.get("stop_reason")
    if stop == "stop":
        return None
    if stop == "toolUse":
        return _error("pi_incomplete", "Pi ended with an uncompleted tool call")
    if stop == "length":
        return _error("truncated", "Pi assistant response hit the token limit")
    if stop == "aborted":
        return _error("aborted", "Pi assistant response was aborted")
    if stop == "error":
        message = last.get("error_message") or retry_error or "Pi assistant reported an error"
        if retry_error and retry_error not in message:
            message = f"{message} ({retry_error})"
        return _error("assistant_error", message)
    return _error("pi_protocol", f"unexpected Pi assistant stopReason {stop!r}")


def _read_artifact(workspace: Path, max_output_bytes: int) -> tuple[str | None, dict[str, Any] | None]:
    path = workspace / "index.html"
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return None, _error("artifact_missing", "workspace/index.html does not exist")
    except OSError as exc:
        return None, _error("artifact_unreadable", f"could not stat index.html: {exc}")
    if stat.S_ISLNK(info.st_mode):
        return None, _error("artifact_symlink", "workspace/index.html must not be a symlink")
    if not stat.S_ISREG(info.st_mode):
        return None, _error("artifact_not_regular", "workspace/index.html is not a regular file")
    if info.st_size > max_output_bytes:
        return None, _error(
            "too_large", f"index.html is {info.st_size} bytes, limit is {max_output_bytes}"
        )
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            return None, _error("artifact_symlink", "workspace/index.html must not be a symlink")
        return None, _error("artifact_unreadable", f"could not open index.html: {exc}")
    try:
        info2 = os.fstat(fd)
        if not stat.S_ISREG(info2.st_mode):
            return None, _error("artifact_not_regular", "workspace/index.html is not a regular file")
        data = bytearray()
        while len(data) <= max_output_bytes:
            chunk = os.read(fd, min(65536, max_output_bytes + 1 - len(data)))
            if not chunk:
                break
            data.extend(chunk)
            if len(data) > max_output_bytes:
                break
    except OSError as exc:
        return None, _error("artifact_unreadable", f"could not read index.html: {exc}")
    finally:
        try:
            os.close(fd)
        except OSError:
            pass
    if len(data) > max_output_bytes:
        return None, _error("too_large", f"index.html exceeds {max_output_bytes} bytes")
    try:
        text = bytes(data).decode("utf-8")
    except UnicodeDecodeError as exc:
        return None, _error("invalid_artifact", f"index.html is not valid UTF-8: {exc}")
    try:
        artifact = parse_artifact(text, max_output_bytes)
    except ArtifactError as exc:
        return None, _error(exc.category, exc.message)
    return artifact, None


def run_pi(handle: ServerHandle, workspace: Path, prompt: str, *, seed: int,
           max_tokens: int, timeout: float, max_output_bytes: int) -> PiRunResult:
    """Run one isolated Pi episode against ``handle`` and return evidence.

    All environment, version, protocol, timeout, and artifact failures are
    returned as structured errors; no expected failure escapes as an exception.
    """
    started = time.monotonic()
    result = PiRunResult()

    if not callable(getattr(handle, "connect_http", None)):
        _add_error(result, "invalid_handle", "handle does not expose connect_http")
        result.elapsed_ms = (time.monotonic() - started) * 1000.0
        return result
    if not isinstance(prompt, str) or "\x00" in prompt:
        _add_error(result, "invalid_arguments", "prompt must be a NUL-free string")
        result.elapsed_ms = (time.monotonic() - started) * 1000.0
        return result
    if type(seed) is not int:
        _add_error(result, "invalid_arguments", "seed must be an integer")
        result.elapsed_ms = (time.monotonic() - started) * 1000.0
        return result
    if type(max_tokens) is not int or max_tokens < 1:
        _add_error(result, "invalid_arguments", "max_tokens must be a positive integer")
        result.elapsed_ms = (time.monotonic() - started) * 1000.0
        return result
    if type(max_output_bytes) is not int or max_output_bytes < 1:
        _add_error(result, "invalid_arguments", "max_output_bytes must be a positive integer")
        result.elapsed_ms = (time.monotonic() - started) * 1000.0
        return result
    if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or \
            not math.isfinite(float(timeout)) or float(timeout) <= 0:
        _add_error(result, "invalid_arguments", "timeout must be a finite positive number")
        result.elapsed_ms = (time.monotonic() - started) * 1000.0
        return result
    deadline = started + float(timeout)

    try:
        workspace_path = Path(workspace)
    except TypeError:
        _add_error(result, "invalid_arguments", "workspace must be a path")
        result.elapsed_ms = (time.monotonic() - started) * 1000.0
        return result
    if not workspace_path.is_absolute():
        workspace_path = workspace_path.resolve()
    try:
        if workspace_path.is_symlink():
            _add_error(result, "workspace_symlink", "workspace must not be a symlink")
            result.elapsed_ms = (time.monotonic() - started) * 1000.0
            return result
        if not workspace_path.is_dir():
            _add_error(result, "workspace_missing", f"workspace is not a directory: {workspace_path}")
            result.elapsed_ms = (time.monotonic() - started) * 1000.0
            return result
    except OSError as exc:
        _add_error(result, "workspace_missing", f"cannot inspect workspace: {exc}")
        result.elapsed_ms = (time.monotonic() - started) * 1000.0
        return result
    try:
        prompt_size = len(prompt.encode("utf-8"))
    except UnicodeEncodeError as exc:
        _add_error(result, "invalid_arguments", f"prompt is not UTF-8 encodable: {exc}")
        result.elapsed_ms = (time.monotonic() - started) * 1000.0
        return result
    if prompt_size > MAX_PROMPT_BYTES:
        _add_error(
            result, "too_large", f"prompt is {prompt_size} bytes, limit is {MAX_PROMPT_BYTES}"
        )
        result.elapsed_ms = (time.monotonic() - started) * 1000.0
        return result

    unavailable = _check_sandbox_binaries()
    if unavailable is not None:
        _maybe_add_error(result, unavailable)
        result.elapsed_ms = (time.monotonic() - started) * 1000.0
        return result

    limits = _limits(max_output_bytes)
    episode_dir: Path | None = None
    agent_dir: Path | None = None
    relay_dir: Path | None = None
    tmp_dir: Path | None = None
    bridge: _RelayBridge | None = None
    server: _ThreadingUnixHTTPServer | None = None
    server_thread: threading.Thread | None = None
    server_started = False
    proc: subprocess.Popen[bytes] | None = None
    state: _EventState | None = None
    stdout_thread: threading.Thread | None = None
    stderr_thread: threading.Thread | None = None
    model_name: str | None = None
    try:
        episode_dir = Path(tempfile.mkdtemp(prefix="inkwell-pi-"))
        agent_dir = episode_dir / "agent"
        relay_dir = episode_dir / "relay"
        tmp_dir = episode_dir / "tmp"
        for directory in (agent_dir, agent_dir / ".config", relay_dir, tmp_dir):
            directory.mkdir(parents=True, exist_ok=True)
        for directory in (agent_dir, relay_dir, tmp_dir):
            try:
                os.chmod(directory, 0o700)
            except OSError:
                pass

        host_env = _isolated_env(agent_dir, tmp_dir)
        version_error = _probe_pi_version(deadline, host_env)
        if version_error is not None:
            _maybe_add_error(result, version_error)
            return result
        result.pi_version = PI_EXPECTED_VERSION

        health, health_error = _probe_health(handle, deadline)
        if health_error is not None or health is None:
            _maybe_add_error(result, health_error or _error("health_error", "health probe failed"))
            return result
        model_name = health["model"]
        result.model = model_name
        _write_models_config(agent_dir, model_name, health["max_ctx"], max_tokens, seed)
        _write_settings_config(agent_dir, timeout)

        bridge = _RelayBridge(
            handle, model=model_name, seed=seed, max_tokens=max_tokens,
            limits=limits, deadline=deadline,
        )
        sock_path = relay_dir / RELAY_SOCKET_NAME
        server = _ThreadingUnixHTTPServer(str(sock_path), _RelayHandler, bridge)
        try:
            os.chmod(sock_path, 0o600)
        except OSError:
            pass
        server_thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        )
        server_thread.start()
        server_started = True

        if time.monotonic() >= deadline:
            _add_error(result, "timeout", f"Pi run exceeded {timeout}s before start")
            return result

        inner = [
            "/bin/sh", "-c", _PI_LAUNCH_SCRIPT.format(port=PI_LOOPBACK_PORT), "pi-run",
            *_pi_argv(model_name, prompt),
        ]
        command = _bwrap_command(workspace_path, agent_dir, relay_dir, inner)
        process_started = time.monotonic()
        state = _EventState(process_started, limits)
        try:
            proc = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
                cwd=str(episode_dir),
                env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"},
                close_fds=True,
            )
        except OSError as exc:
            _add_error(result, "spawn_error", f"could not start Pi sandbox: {exc}")
            return result

        stdout_thread = threading.Thread(target=_read_stdout, args=(proc.stdout, state), daemon=True)
        stderr_thread = threading.Thread(target=_read_stderr, args=(proc.stderr, state), daemon=True)
        stdout_thread.start()
        stderr_thread.start()

        killed_error: dict[str, Any] | None = None
        while True:
            with state.lock:
                state_error = state.error
            bridge_error = bridge.fatal()
            now = time.monotonic()
            if state_error is not None:
                killed_error = state_error
                _kill_process_group(proc)
                break
            if bridge_error is not None:
                killed_error = bridge_error
                _kill_process_group(proc)
                break
            if now >= deadline:
                killed_error = _error("timeout", f"Pi run exceeded {timeout}s")
                _kill_process_group(proc)
                break
            if proc.poll() is not None:
                break
            time.sleep(0.005)

        if proc.poll() is None:
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                killed_error = killed_error or _error("process_hang", "Pi did not exit after stdout closed")
                _kill_process_group(proc)

        if killed_error is not None:
            bridge.abort_connections()
        bridge.wait_idle(2.0 if killed_error is None else 1.0)
        if bridge.active:
            bridge.abort_connections()
            bridge.wait_idle(0.5)
        bridge.begin_close()

        for thread in (stdout_thread, stderr_thread):
            if thread is not None:
                thread.join(timeout=3.0)
        for pipe in (proc.stdout, proc.stderr):
            try:
                if pipe is not None:
                    pipe.close()
            except OSError:
                pass

        with state.lock:
            stderr_text = bytes(state.stderr_tail).decode("utf-8", errors="replace")
            state_errors = [dict(item) for item in state.errors]
            state_final_error = state.error
            turns = [dict(item) for item in state.turns]
            tool_events = [dict(item) for item in state.tool_events]
            assistant_messages = [dict(item) for item in state.assistant_messages]
            stdout_total = state.stdout_total
            stderr_total = state.stderr_total
        request_records = bridge.snapshot_requests()
        bridge_errors = bridge.snapshot_errors()
        bridge_final_error = bridge.fatal()

        result.exit_code = proc.returncode
        result.stdout_bytes = stdout_total
        result.stderr_bytes = stderr_total
        result.stderr_excerpt = stderr_text[-4000:] if stderr_text else None
        result.turns = turns
        result.tool_events = tool_events
        result.assistant_messages = assistant_messages
        result.requests = request_records
        if request_records:
            last_response = request_records[-1].get("response")
            if isinstance(last_response, dict):
                if isinstance(last_response.get("finish_reason"), str):
                    result.finish_reason = last_response["finish_reason"]
                if isinstance(last_response.get("usage"), dict):
                    result.usage_reported = dict(last_response["usage"])
        result.stream_stats = {
            "chat_requests": len(request_records),
            "turns": len(turns),
            "tool_executions": len(tool_events),
            "stdout_bytes": stdout_total,
            "stderr_bytes": stderr_total,
            "max_turns": limits["turns"],
            "max_stdout_bytes": limits["stdout"],
            "max_stderr_bytes": limits["stderr"],
            "timing": "monotonic",
            "usage_reported_trusted": False,
        }

        primary = killed_error or state_final_error or bridge_final_error
        if primary is not None:
            _maybe_add_error(result, primary)
        for err in state_errors:
            if err != primary and err not in result.errors:
                result.errors.append(err)
        for err in bridge_errors:
            if err != primary and err not in result.errors:
                result.errors.append(err)
        if primary is not None:
            return result
        if result.exit_code != 0:
            _add_error(
                result, "process_exit",
                f"Pi exited with code {result.exit_code}",
                exit_code=result.exit_code,
                stderr_excerpt=result.stderr_excerpt,
            )
            return result
        assistant_error = _assistant_outcome(state)
        if assistant_error is not None:
            _maybe_add_error(result, assistant_error)
            return result
        if not request_records:
            _add_error(result, "pi_protocol", "Pi completed without issuing any chat request")
            return result

        artifact, artifact_error = _read_artifact(workspace_path, max_output_bytes)
        if artifact_error is not None or artifact is None:
            _maybe_add_error(result, artifact_error or _error("invalid_artifact", "no artifact"))
            return result
        artifact_bytes = len(artifact.encode("utf-8"))
        artifact_sha = hashlib.sha256(artifact.encode("utf-8")).hexdigest()
        result.artifact = artifact
        result.artifact_sha256 = artifact_sha
        result.artifact_bytes = artifact_bytes
        result.output_bytes = artifact_bytes
        result.output_sha256 = artifact_sha
        result.status = "ok"
        result.error = None
        return result
    except Exception as exc:  # defensive: never crash the evaluator over one episode
        _add_error(result, "internal_error", f"{type(exc).__name__}: {exc}")
        if proc is not None and proc.poll() is None:
            _kill_process_group(proc)
        return result
    finally:
        if proc is not None:
            if proc.poll() is None:
                _kill_process_group(proc)
            for pipe in (proc.stdout, proc.stderr):
                try:
                    if pipe is not None:
                        pipe.close()
                except OSError:
                    pass
        if bridge is not None:
            bridge.begin_close()
            bridge.abort_connections()
            bridge.wait_idle(0.2)
        if server is not None:
            if server_started:
                try:
                    server.shutdown()
                except Exception:
                    pass
            try:
                server.server_close()
            except Exception:
                pass
        if server_thread is not None:
            server_thread.join(timeout=1.0)
        if episode_dir is not None:
            shutil.rmtree(episode_dir, ignore_errors=True)
        result.elapsed_ms = (time.monotonic() - started) * 1000.0
