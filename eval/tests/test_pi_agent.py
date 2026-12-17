"""CPU-only tests for the isolated Pi runner and trusted relay."""

from __future__ import annotations

import json
import shutil
import socketserver
import subprocess
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler
from pathlib import Path

from evaluator_fixtures import temp_dir
from inkwell_eval import pi_agent
from inkwell_eval.pi_agent import (
    ChatContractError, PiRunResult, _EventState, _apply_sse_tool_call_delta,
    _bwrap_command, _http_idle_timeout_ms, _parse_jsonl_line, _read_artifact,
    _write_settings_config, run_pi, validate_chat_request,
)
from inkwell_eval.protocol import CellSpec, PolicySpec, SamplingSpec, ServeSurface
from inkwell_eval.sandbox import UnixHttpConnection
from inkwell_eval.scoring import _strict_pi_episode_evidence_errors
from inkwell_eval.tasks import generate_task


def _chat_body(**overrides):
    body = {
        "model": "mock-model",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hello"}]}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_completion_tokens": 96,
        "seed": 42,
        "tools": [
            {"type": "function", "function": {"name": "read", "parameters": {}}},
            {"type": "function", "function": {"name": "edit", "parameters": {}}},
        ],
    }
    body.update(overrides)
    return json.dumps(body).encode("utf-8")


class RequestContractTests(unittest.TestCase):
    def test_accepts_the_pi_contract_and_reports_evidence(self):
        evidence = validate_chat_request(
            _chat_body(), model="mock-model", seed=42, max_tokens=96
        )
        self.assertEqual(evidence["cap_field"], "max_completion_tokens")
        self.assertEqual(evidence["cap_value"], 96)
        self.assertEqual(evidence["seed"], 42)
        self.assertIsNone(evidence["reasoning_effort"])
        self.assertEqual(evidence["sampling_overrides"], [])
        self.assertEqual(evidence["tool_names"], ["read", "edit"])
        self.assertEqual(evidence["assistant_tool_calls"], [])
        self.assertEqual(evidence["tool_call_associations"], [])
        # A null reasoning_effort is equivalent to the server default.
        self.assertEqual(
            validate_chat_request(
                _chat_body(reasoning_effort=None), model="mock-model", seed=42, max_tokens=96
            )["reasoning_effort"],
            None,
        )

    def test_rejects_cap_seed_reasoning_and_sampling_violations(self):
        cases = [
            ("wrong-cap", _chat_body(max_completion_tokens=95)),
            ("wrong-cap-type", _chat_body(max_completion_tokens=True)),
            ("both-caps", _chat_body(max_tokens=96)),
            ("missing-cap", _chat_body(seed=42)),
            ("wrong-seed", _chat_body(seed=43)),
            ("missing-seed", _chat_body(seed=None)),
            ("wrong-model", _chat_body(model="other")),
            ("temperature", _chat_body(temperature=0.7)),
            ("top-p", _chat_body(top_p=0.95)),
            ("stop", _chat_body(stop=["</html>"])),
            ("n", _chat_body(n=2)),
            ("reasoning-effort", _chat_body(reasoning_effort="high")),
            ("thinking", _chat_body(thinking=True)),
            ("stream-false", _chat_body(stream=False)),
            ("no-usage-request", _chat_body(stream_options={"include_usage": False})),
            ("unknown-field", _chat_body(prefix_cache=True)),
        ]
        for name, body in cases:
            if name == "both-caps":
                body = json.dumps(json.loads(body) | {"max_tokens": 96}).encode("utf-8")
            if name == "missing-cap":
                data = json.loads(body)
                data.pop("max_completion_tokens", None)
                data.pop("max_tokens", None)
                body = json.dumps(data).encode("utf-8")
            with self.subTest(name=name):
                with self.assertRaises(ChatContractError):
                    validate_chat_request(body, model="mock-model", seed=42, max_tokens=96)

    def test_captures_strict_assistant_tool_ids_names_and_tool_associations(self):
        body = json.loads(_chat_body())
        body["messages"].extend([
            {
                "role": "assistant",
                "content": "PRIVATE-CONTENT-MUST-NOT-APPEAR",
                "tool_calls": [{
                    "id": "call_read_1",
                    "type": "function",
                    "function": {
                        "name": "read",
                        "arguments": "{\"path\":\"index.html\"}",
                    },
                }],
            },
            {
                "role": "tool",
                "tool_call_id": "call_read_1",
                "name": "read",
                "content": "PRIVATE-TOOL-CONTENT-MUST-NOT-APPEAR",
            },
        ])
        evidence = validate_chat_request(
            json.dumps(body).encode("utf-8"), model="mock-model", seed=42, max_tokens=96
        )
        self.assertEqual(evidence["assistant_tool_calls"], [
            {"message_index": 1, "id": "call_read_1", "name": "read"}
        ])
        self.assertEqual(evidence["tool_call_associations"], [{
            "message_index": 2,
            "tool_call_id": "call_read_1",
            "assistant_message_index": 1,
            "name": "read",
        }])
        captured = json.dumps({
            "calls": evidence["assistant_tool_calls"],
            "associations": evidence["tool_call_associations"],
        })
        self.assertNotIn("PRIVATE", captured)
        self.assertNotIn("arguments", captured)
        self.assertNotIn("content", captured)

    def test_rejects_malformed_tool_call_ids_shapes_and_associations(self):
        base_messages = json.loads(_chat_body())["messages"]

        def request(messages):
            data = json.loads(_chat_body())
            data["messages"] = messages
            return json.dumps(data).encode("utf-8")

        def assistant(call):
            return {"role": "assistant", "content": None, "tool_calls": [call]}

        good_call = {
            "id": "call_read_1", "type": "function",
            "function": {"name": "read", "arguments": "{}"},
        }
        cases = [
            ("empty-id", base_messages + [
                assistant({**good_call, "id": ""}),
                {"role": "tool", "tool_call_id": "", "content": "x"},
            ], "malformed_tool_call"),
            ("numeric-id", base_messages + [
                assistant({**good_call, "id": 7}),
                {"role": "tool", "tool_call_id": "call_read_1", "content": "x"},
            ], "malformed_tool_call"),
            ("space-id", base_messages + [
                assistant({**good_call, "id": "bad id"}),
                {"role": "tool", "tool_call_id": "call_read_1", "content": "x"},
            ], "malformed_tool_call"),
            ("newline-id", base_messages + [
                assistant({**good_call, "id": "call\n1"}),
                {"role": "tool", "tool_call_id": "call_read_1", "content": "x"},
            ], "malformed_tool_call"),
            ("missing-id", base_messages + [
                assistant({"type": "function", "function": {"name": "read", "arguments": "{}"}}),
                {"role": "tool", "tool_call_id": "call_read_1", "content": "x"},
            ], "malformed_tool_call"),
            ("assistant-tool-name-not-string", base_messages + [
                assistant({**good_call, "function": {"name": 5, "arguments": "{}"}}),
                {"role": "tool", "tool_call_id": "call_read_1", "content": "x"},
            ], "malformed_tool_call"),
            ("unrecognized-assistant-tool", base_messages + [
                assistant({**good_call, "function": {"name": "bash", "arguments": "{}"}}),
                {"role": "tool", "tool_call_id": "call_read_1", "content": "x"},
            ], "disallowed_tool"),
            ("arguments-not-string", base_messages + [
                assistant({**good_call, "function": {"name": "read", "arguments": {}}}),
                {"role": "tool", "tool_call_id": "call_read_1", "content": "x"},
            ], "malformed_tool_call"),
            ("tool-calls-not-array", base_messages + [
                {"role": "assistant", "content": None, "tool_calls": {"id": "call_read_1"}},
            ], "malformed_tool_call"),
            ("function-not-object", base_messages + [
                assistant({"id": "call_read_1", "function": "read"}),
                {"role": "tool", "tool_call_id": "call_read_1", "content": "x"},
            ], "malformed_tool_call"),
            ("duplicate-assistant-id", base_messages + [
                assistant(good_call),
                assistant(good_call),
                {"role": "tool", "tool_call_id": "call_read_1", "content": "x"},
            ], "malformed_tool_call"),
            ("orphan-tool-id", base_messages + [
                {"role": "tool", "tool_call_id": "call_missing", "content": "x"},
            ], "malformed_tool_call"),
            ("malformed-tool-result-id", base_messages + [
                assistant(good_call),
                {"role": "tool", "tool_call_id": "bad id", "content": "x"},
            ], "malformed_tool_call"),
            ("duplicate-tool-result", base_messages + [
                assistant(good_call),
                {"role": "tool", "tool_call_id": "call_read_1", "content": "x"},
                {"role": "tool", "tool_call_id": "call_read_1", "content": "y"},
            ], "malformed_tool_call"),
        ]
        for name, messages, category in cases:
            with self.subTest(name=name):
                with self.assertRaises(ChatContractError) as ctx:
                    validate_chat_request(
                        request(messages), model="mock-model", seed=42, max_tokens=96
                    )
                self.assertEqual(ctx.exception.category, category)

    def test_rejects_bad_tools_non_utf8_and_oversized_bodies(self):
        with self.assertRaises(ChatContractError) as ctx:
            validate_chat_request(
                _chat_body(tools=[{"type": "function", "function": {"name": "bash"}}]),
                model="mock-model", seed=42, max_tokens=96,
            )
        self.assertEqual(ctx.exception.category, "disallowed_tool")
        with self.assertRaises(ChatContractError) as ctx:
            validate_chat_request(b"\xff\xfe", model="mock-model", seed=42, max_tokens=96)
        self.assertEqual(ctx.exception.category, "invalid_utf8")
        with self.assertRaises(ChatContractError) as ctx:
            validate_chat_request(
                _chat_body(), model="mock-model", seed=42, max_tokens=96,
                max_request_bytes=16,
            )
        self.assertEqual(ctx.exception.category, "too_large")


class StreamedToolCallDeltaTests(unittest.TestCase):
    def test_accepts_complete_and_fragment_updates_and_tracks_id_name(self):
        states = {}
        _apply_sse_tool_call_delta({
            "index": 0, "id": "call_read_1", "type": "function",
            "function": {"name": "read", "arguments": "{\"path\""},
        }, 0, states)
        _apply_sse_tool_call_delta({
            "index": 0, "function": {"arguments": ": \"index.html\"}"},
        }, 0, states)
        _apply_sse_tool_call_delta({
            "index": 1, "id": "call_edit_2", "type": "function",
            "function": {"name": "edit", "arguments": "{}"},
        }, 1, states)
        self.assertEqual(states[0]["id"], "call_read_1")
        self.assertEqual(states[0]["name"], "read")
        self.assertEqual(states[1]["id"], "call_edit_2")
        self.assertEqual(states[1]["name"], "edit")

    def test_rejects_malformed_ids_shapes_and_unrecognized_tools(self):
        cases = [
            ("not-object", ["bad"], 0, "malformed_tool_call"),
            ("missing-index", [{"id": "call_1", "function": {"name": "read", "arguments": "{}"}}], 0, "malformed_tool_call"),
            ("bool-index", [{"index": True, "id": "call_1", "function": {"name": "read", "arguments": "{}"}}], 0, "malformed_tool_call"),
            ("negative-index", [{"index": -1, "id": "call_1", "function": {"name": "read", "arguments": "{}"}}], 0, "malformed_tool_call"),
            ("empty-id", [{"index": 0, "id": "", "function": {"name": "read", "arguments": "{}"}}], 0, "malformed_tool_call"),
            ("numeric-id", [{"index": 0, "id": 9, "function": {"name": "read", "arguments": "{}"}}], 0, "malformed_tool_call"),
            ("space-id", [{"index": 0, "id": "bad id", "function": {"name": "read", "arguments": "{}"}}], 0, "malformed_tool_call"),
            ("control-id", [{"index": 0, "id": "call\n1", "function": {"name": "read", "arguments": "{}"}}], 0, "malformed_tool_call"),
            ("missing-name", [{"index": 0, "id": "call_1", "function": {"arguments": "{}"}}], 0, "malformed_tool_call"),
            ("missing-id", [{"index": 0, "function": {"name": "read", "arguments": "{}"}}], 0, "malformed_tool_call"),
            ("name-not-string", [{"index": 0, "id": "call_1", "function": {"name": 1, "arguments": "{}"}}], 0, "malformed_tool_call"),
            ("unrecognized-name", [{"index": 0, "id": "call_1", "function": {"name": "bash", "arguments": "{}"}}], 0, "disallowed_tool"),
            ("function-not-object", [{"index": 0, "id": "call_1", "function": "read"}], 0, "malformed_tool_call"),
            ("arguments-not-string", [{"index": 0, "id": "call_1", "function": {"name": "read", "arguments": {}}}], 0, "malformed_tool_call"),
            ("empty-delta", [{"index": 0}], 0, "malformed_tool_call"),
            ("bad-type", [{"index": 0, "id": "call_1", "type": "tool", "function": {"name": "read", "arguments": "{}"}}], 0, "malformed_tool_call"),
        ]
        for name, entries, position, category in cases:
            with self.subTest(name=name):
                with self.assertRaises(ChatContractError) as ctx:
                    _apply_sse_tool_call_delta(entries[0], position, {})
                self.assertEqual(ctx.exception.category, category)

        # Duplicate id across indices, changed id/name and continuation without initial id.
        states = {}
        _apply_sse_tool_call_delta({
            "index": 0, "id": "call_1", "function": {"name": "read", "arguments": "{}"},
        }, 0, states)
        with self.assertRaises(ChatContractError) as ctx:
            _apply_sse_tool_call_delta({
                "index": 1, "id": "call_1", "function": {"name": "edit", "arguments": "{}"},
            }, 0, states)
        self.assertEqual(ctx.exception.category, "malformed_tool_call")
        with self.assertRaises(ChatContractError) as ctx:
            _apply_sse_tool_call_delta({"index": 0, "function": {"arguments": "{}"}}, 0, {})
        self.assertEqual(ctx.exception.category, "malformed_tool_call")


class SettingsTests(unittest.TestCase):
    def test_settings_disable_retries_and_bound_http_idle_timeout_to_episode(self):
        root = temp_dir("pi-agent-settings-")
        try:
            idle_ms = _write_settings_config(root, 120.0)
            self.assertEqual(idle_ms, 120000)
            settings = json.loads((root / "settings.json").read_text(encoding="utf-8"))
            self.assertEqual(settings["transport"], "sse")
            self.assertEqual(settings["httpIdleTimeoutMs"], 120000)
            self.assertIs(settings["retry"]["enabled"], False)
            self.assertEqual(settings["retry"]["maxRetries"], 0)
            self.assertEqual(settings["retry"]["provider"]["maxRetries"], 0)
            self.assertEqual(settings["retry"]["provider"]["timeoutMs"], 120000)
            self.assertEqual(settings["cacheWarming"], "off")
            self.assertEqual(_http_idle_timeout_ms(0.1), 1000)
            self.assertEqual(_http_idle_timeout_ms(300.0), 300000)
        finally:
            shutil.rmtree(root, ignore_errors=True)


class EventMonitoringTests(unittest.TestCase):
    def _state(self, turns=8):
        limits = {"stdout": 1024 * 1024, "stderr": 1024 * 1024,
                  "event_line": 1024 * 1024, "request": 1024 * 1024,
                  "sse": 1024 * 1024, "sse_line": 1024 * 1024, "turns": turns}
        return _EventState(time.monotonic(), limits)

    def test_monitors_literal_read_and_edit_tool_execution_end(self):
        state = self._state()
        events = [
            {"type": "turn_start"},
            {"type": "tool_execution_start", "toolCallId": "c1", "toolName": "read",
             "args": {"path": "index.html"}},
            {"type": "tool_execution_end", "toolCallId": "c1", "toolName": "read",
             "isError": False, "result": {"content": []}},
            {"type": "tool_execution_start", "toolCallId": "c2", "toolName": "edit",
             "args": {"path": "index.html", "edits": [{"oldText": "a", "newText": "b"}]}},
            {"type": "tool_execution_end", "toolCallId": "c2", "toolName": "edit",
             "isError": False},
            {"type": "message_end", "message": {"role": "assistant", "content": [], "stopReason": "stop"}},
        ]
        for event in events:
            state.process_event(event, time.monotonic())
        self.assertIsNone(state.error)
        self.assertEqual([e["toolName"] for e in state.tool_events], ["read", "edit"])
        self.assertEqual(state.tool_events[0]["args"]["path"], "index.html")
        self.assertEqual(state.tool_events[1]["args"]["edit_count"], 1)

    def test_any_non_literal_tool_name_is_fatal(self):
        for name in ("bash", "write", "Read", "edit ", "", None):
            with self.subTest(name=name):
                state = self._state()
                state.process_event({"type": "turn_start"}, time.monotonic())
                state.process_event(
                    {"type": "tool_execution_end", "toolCallId": "c", "toolName": name,
                     "isError": False},
                    time.monotonic(),
                )
                self.assertIsNotNone(state.error)
                self.assertEqual(state.error["category"], "disallowed_tool")

    def test_bounds_turns_and_rejects_non_jsonl(self):
        state = self._state(turns=2)
        for _ in range(3):
            state.process_event({"type": "turn_start"}, time.monotonic())
        self.assertEqual(state.error["category"], "too_many_turns")

        state = self._state()
        self.assertFalse(_parse_jsonl_line(state, b"not json", time.monotonic()))
        self.assertEqual(state.error["category"], "pi_protocol")
        state = self._state()
        self.assertFalse(_parse_jsonl_line(state, b"\xff", time.monotonic()))
        self.assertEqual(state.error["category"], "invalid_utf8")


class ArtifactTests(unittest.TestCase):
    def test_reads_valid_artifact_and_rejects_symlinks_and_oversize(self):
        root = temp_dir("pi-agent-artifact-")
        try:
            workspace = root / "work"
            workspace.mkdir()
            target = root / "outside.html"
            target.write_text("<!DOCTYPE html><html><body>outside</body></html>", encoding="utf-8")
            (workspace / "index.html").symlink_to(target)
            artifact, err = _read_artifact(workspace, 4096)
            self.assertIsNone(artifact)
            self.assertEqual(err["category"], "artifact_symlink")

            (workspace / "index.html").unlink()
            (workspace / "index.html").write_text(
                "  <!DOCTYPE html>\n<html><body>ok</body></html>\n", encoding="utf-8"
            )
            artifact, err = _read_artifact(workspace, 4096)
            self.assertIsNone(err)
            self.assertEqual(artifact, "<!DOCTYPE html>\n<html><body>ok</body></html>")

            (workspace / "index.html").write_text(
                "<!DOCTYPE html><html>" + ("x" * 5000) + "</html>", encoding="utf-8"
            )
            artifact, err = _read_artifact(workspace, 4096)
            self.assertIsNone(artifact)
            self.assertEqual(err["category"], "too_large")

            (workspace / "index.html").unlink()
            artifact, err = _read_artifact(workspace, 4096)
            self.assertIsNone(artifact)
            self.assertEqual(err["category"], "artifact_missing")
        finally:
            shutil.rmtree(root, ignore_errors=True)


class SandboxIsolationTests(unittest.TestCase):
    def test_sandbox_mounts_only_allowed_paths_and_hides_host_state(self):
        root = temp_dir("pi-agent-sandbox-")
        try:
            workspace = root / "work"
            agent = root / "agent"
            relay = root / "relay"
            for directory in (workspace, agent, relay):
                directory.mkdir()
            (workspace / "index.html").write_text("<!DOCTYPE html><html></html>", encoding="utf-8")
            canary = root / "grader-secret.txt"
            canary.write_text("secret", encoding="utf-8")
            hidden = root / "hidden-checkpoint"
            hidden.mkdir()
            (hidden / "weights.bin").write_text("weights", encoding="utf-8")

            prefix = pi_agent._bwrap_prefix(workspace, agent, relay)
            self.assertIn("--unshare-all", prefix)
            self.assertIn("--clearenv", prefix)
            sources = []
            for index, item in enumerate(prefix):
                if item in ("--ro-bind", "--bind") and index + 1 < len(prefix):
                    sources.append(prefix[index + 1])
            self.assertEqual(
                sorted(s for s in sources if s not in {str(workspace), str(agent), str(relay)}),
                sorted(["/usr", "/bin", "/lib", "/lib64"]),
            )
            self.assertNotIn("/etc", sources)
            self.assertNotIn(str(canary), sources)
            self.assertNotIn(str(hidden), sources)
            self.assertNotIn("--share-net", prefix)

            program = (
                "import os, socket;"
                f"assert not os.path.exists({str(canary)!r});"
                f"assert not os.path.exists({str(hidden)!r});"
                f"assert not os.path.exists({str(workspace)!r});"
                "assert os.path.isfile('/workspace/index.html');"
                "assert 'SECRET_TOKEN' not in os.environ;"
                "assert [name for _, name in socket.if_nameindex()] == ['lo'];"
                "print('isolated')"
            )
            command = _bwrap_command(
                workspace, agent, relay, ["/usr/bin/python3", "-c", program]
            )
            result = subprocess.run(
                command, capture_output=True, text=True, timeout=10,
                env={"PATH": "/usr/bin:/bin", "SECRET_TOKEN": "leaked"},
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.strip(), "isolated")
        finally:
            shutil.rmtree(root, ignore_errors=True)


class _UnixHTTPServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True


class _FakeInkwellHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def _send_json(self, status: int, obj: dict) -> None:
        body = json.dumps(obj).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except OSError:
            pass

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._send_json(
                200, {"status": "ok", "model": self.server.model, "max_ctx": 4096}
            )
        else:
            self._send_json(404, {"error": {"message": "not found"}})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/v1/chat/completions":
            self._send_json(404, {"error": {"message": "not found"}})
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        body = json.loads(raw.decode("utf-8"))
        self.server.requests.append(body)  # type: ignore[attr-defined]
        response = self.server.responder(body, self)  # type: ignore[attr-defined]
        if response is None:
            return
        status, ctype, payload = response
        if status != 200:
            self._send_json(status, {"error": {"message": ctype}})
            return
        try:
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.end_headers()
            self.wfile.write(payload)
            self.wfile.flush()
        except OSError:
            pass


class _FakeHandle:
    def __init__(self, socket_path: Path, inkwell: _FakeInkwell | None = None,
                 session_id: str = "fake-session"):
        self.socket_path = socket_path
        self.inkwell = inkwell
        self.session_id = session_id

    def connect_http(self, timeout: float) -> UnixHttpConnection:
        return UnixHttpConnection(self.socket_path, timeout)

    def stderr_position(self) -> int:
        return len(self.inkwell.server.stderr) if self.inkwell is not None else 0

    def stderr_text(self, since: int = 0) -> str:
        if self.inkwell is None:
            return ""
        return bytes(self.inkwell.server.stderr[since:]).decode("utf-8", errors="replace")


class _FakeInkwell:
    def __init__(self, root: Path, responder, *,
                 model: str = "mock-model"):
        self.socket_path = root / f"inkwell-{time.monotonic_ns()}.sock"
        self.server = _UnixHTTPServer(str(self.socket_path), _FakeInkwellHandler)
        self.server.requests = []
        self.server.responder = responder
        self.server.model = model
        self.server.stderr = bytearray()
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def handle(self) -> _FakeHandle:
        return _FakeHandle(self.socket_path, self)

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)


def _sse(payloads: list[dict]) -> bytes:
    return ("".join("data: " + json.dumps(item) + "\n\n" for item in payloads)
            + "data: [DONE]\n\n").encode("utf-8")


def _tool_call_chunk(call_id: str, name: str, arguments: dict) -> dict:
    return {
        "choices": [{
            "index": 0,
            "delta": {
                "role": "assistant",
                "tool_calls": [{
                    "index": 0, "id": call_id, "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments)},
                }],
            },
            "finish_reason": None,
        }]
    }


def _finish_chunks(finish_reason: str, usage: dict | None) -> list[dict]:
    chunks = [{"choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]}]
    if usage is not None:
        chunks.append({"choices": [], "usage": usage})
    return chunks


def _strict_serve_chat_provenance(seed: int, *, max_tokens: int, model_path: str,
                                  ctx: int) -> dict:
    return {
        "schema": 1,
        "surface": "serve_chat",
        "strict_eval": True,
        "effort": 0.0,
        "backend": {
            "backend": "engine",
            "runtime": {},
            "model_path": model_path,
            "max_ctx": ctx,
            "sampling_config": {"state": "loaded", "do_sample": True},
        },
        "sampling": {
            "resolved": {
                "do_sample": True,
                "temperature": 0.7,
                "top_k": 40,
                "top_p": 0.95,
                "min_p": 0.05,
                "model_path": model_path,
                "max_ctx": ctx,
                "seed": seed,
                "max_tokens": max_tokens,
                "stop": [],
                "chat_mode": True,
                "repeat_penalty": 1.0,
                "presence_penalty": 0.0,
                "frequency_penalty": 0.0,
            },
            "provenance": {
                "fields": [
                    {"field": "temperature", "source": "checkpoint_config"},
                    {"field": "top_k", "source": "checkpoint_config"},
                    {"field": "top_p", "source": "checkpoint_config"},
                    {"field": "min_p", "source": "checkpoint_config"},
                ]
            },
        },
    }


def _emit_strict_turn_stderr(handler, *, seed: int, max_tokens: int, model_path: str,
                             ctx: int, usage: dict,
                             stats_overrides: dict | None = None) -> None:
    provenance = _strict_serve_chat_provenance(
        seed, max_tokens=max_tokens, model_path=model_path, ctx=ctx,
    )
    stats = {
        "schema": 1,
        "finish_reason": "stop",
        "prompt_tokens": usage["prompt_tokens"],
        "prefilled_tokens": usage["prompt_tokens"],
        "completion_tokens": usage["completion_tokens"],
        "prefill_ms": 1.0,
        "decode_ms": 0.5,
    }
    if stats_overrides:
        stats.update(stats_overrides)
    handler.server.stderr.extend((
        "inkwell-eval-provenance: " + json.dumps(provenance) + "\n"
        "inkwell-eval-stats: " + json.dumps(stats) + "\n"
    ).encode("utf-8"))


class RunPiIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.root = temp_dir("pi-agent-run-")
        self.workspace = self.root / "work"
        self.workspace.mkdir()
        (self.workspace / "index.html").write_text(
            "<!DOCTYPE html>\n<html><body><p>hello</p></body></html>\n", encoding="utf-8"
        )
        self.fake: _FakeInkwell | None = None

    def tearDown(self):
        if self.fake is not None:
            self.fake.close()
        shutil.rmtree(self.root, ignore_errors=True)

    def _run(self, responder, **overrides):
        self.fake = _FakeInkwell(self.root, responder)
        values = dict(
            seed=42, max_tokens=96, timeout=20.0, max_output_bytes=262144,
        )
        values.update(overrides)
        return run_pi(
            _FakeHandle(self.fake.socket_path), self.workspace,
            "Fix index.html: replace hello with world.", **values,
        )

    def test_real_pi_reads_edits_and_returns_index_html_artifact(self):
        def responder(body, handler):
            count = len(handler.server.requests)
            if count == 1:
                events = [
                    _tool_call_chunk("call_read", "read", {"path": "index.html"}),
                    *_finish_chunks("tool_calls", {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}),
                ]
                return 200, "text/event-stream", _sse(events)
            if count == 2:
                events = [
                    _tool_call_chunk("call_edit", "edit", {
                        "path": "index.html",
                        "edits": [{"oldText": "hello", "newText": "world"}],
                    }),
                    *_finish_chunks("tool_calls", {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25}),
                ]
                return 200, "text/event-stream", _sse(events)
            events = [
                {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "Done."},
                              "finish_reason": None}]},
                *_finish_chunks("stop", {"prompt_tokens": 30, "completion_tokens": 2, "total_tokens": 32}),
            ]
            return 200, "text/event-stream", _sse(events)

        result = self._run(responder)
        self.assertIsInstance(result, PiRunResult)
        self.assertTrue(result.ok, result.error)
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.pi_version, "1.10.0")
        self.assertEqual(result.model, "mock-model")
        self.assertEqual(result.artifact,
                         "<!DOCTYPE html>\n<html><body><p>world</p></body></html>")
        self.assertEqual(result.output_bytes, result.artifact_bytes)
        self.assertEqual(result.finish_reason, "stop")
        self.assertEqual(result.usage_reported["total_tokens"], 32)
        self.assertEqual([e["toolName"] for e in result.tool_events], ["read", "edit"])
        self.assertTrue(all(e["isError"] is False for e in result.tool_events))
        self.assertNotIn("settings.json error", result.stderr_excerpt or "")
        self.assertNotIn("models.json error", result.stderr_excerpt or "")
        self.assertEqual(len(result.requests), 3)
        for record in result.requests:
            self.assertTrue(record["response"]["terminal_ok"])
            self.assertEqual(record["request"]["seed"], 42)
            self.assertEqual(record["request"]["cap_value"], 96)
            self.assertIsNone(record["request"]["reasoning_effort"])
            self.assertEqual(record["request"]["sampling_overrides"], [])
            self.assertEqual(record["request"]["tool_names"], ["read", "edit"])
            self.assertNotIn("content", json.dumps(record["request"]).lower())
        request0, request1, request2 = [r["request"] for r in result.requests]
        response0, response1, response2 = [r["response"] for r in result.requests]
        self.assertEqual(request0["assistant_tool_calls"], [])
        self.assertEqual(request0["tool_call_associations"], [])
        self.assertEqual(response0["tool_calls"], [
            {"index": 0, "id": "call_read", "name": "read"}
        ])
        self.assertEqual(request1["assistant_tool_calls"], [
            {"message_index": 2, "id": "call_read", "name": "read"}
        ])
        self.assertEqual(request1["tool_call_associations"], [{
            "message_index": 3,
            "tool_call_id": "call_read",
            "assistant_message_index": 2,
            "name": "read",
        }])
        self.assertEqual(response1["tool_calls"], [
            {"index": 0, "id": "call_edit", "name": "edit"}
        ])
        self.assertEqual(request2["assistant_tool_calls"], [
            {"message_index": 2, "id": "call_read", "name": "read"},
            {"message_index": 4, "id": "call_edit", "name": "edit"},
        ])
        self.assertEqual(request2["tool_call_associations"], [
            {"message_index": 3, "tool_call_id": "call_read",
             "assistant_message_index": 2, "name": "read"},
            {"message_index": 5, "tool_call_id": "call_edit",
             "assistant_message_index": 4, "name": "edit"},
        ])
        self.assertEqual(response2["tool_calls"], [])
        self.assertEqual(response2["finish_reason"], "stop")
        for response in (response0, response1, response2):
            for item in response["tool_calls"]:
                self.assertEqual(set(item), {"index", "id", "name"})
        self.assertEqual(len(result.turns), 3)
        self.assertGreater(result.elapsed_ms, 0.0)
        self.assertEqual(result["status"], "ok")
        self.assertTrue(result["ok"])
        self.assertEqual(result.to_dict()["artifact"], result.artifact)
        self.assertEqual(result.receipt_dict()["ok"], True)

    def test_official_serve_surface_pi_episode_accepts_strict_turn_evidence(self):
        task = generate_task(4242, 0, family="pi_html")
        sampling = SamplingSpec(
            temperature=0.7, top_p=0.95, top_k=40, min_p=0.05,
            max_tokens=96, seed_base=42, stop=(),
        )
        cell = CellSpec(
            name="dedicated", profile="dedicated", ctx=4096,
            effort="none", kv_mode=None,
        )
        policy = PolicySpec(
            timeout_s=30.0, max_output_bytes=262144,
            server_startup_timeout_s=60.0,
        )
        checkpoint_path = "/fixtures/inkwell-official/model"
        model_path = "/inkwell-model/model"
        seed = 42
        usages = [
            {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            {"prompt_tokens": 20, "completion_tokens": 4, "total_tokens": 24},
            {"prompt_tokens": 30, "completion_tokens": 2, "total_tokens": 32},
        ]
        wrong_selector = task.spec["wrong_selector_class"]
        right_selector = task.spec["selector_class"]
        old_text = f'querySelectorAll(".{wrong_selector}")'
        new_text = f'querySelectorAll(".{right_selector}")'
        self.assertIn(old_text, task.broken_html)

        modes = (
            ("legacy_absent", (None, None, None)),
            (
                "explicit_cached_continuation",
                (
                    {"cached_prompt_tokens": 0},
                    {"prefilled_tokens": 10, "cached_prompt_tokens": 10},
                    {"prefilled_tokens": 12, "cached_prompt_tokens": 18},
                ),
            ),
        )
        for label, stats_overrides in modes:
            with self.subTest(mode=label):
                if self.fake is not None:
                    self.fake.close()
                    self.fake = None

                def responder(body, handler, stats_overrides=stats_overrides):
                    count = len(handler.server.requests)
                    usage = usages[count - 1]
                    _emit_strict_turn_stderr(
                        handler, seed=seed, max_tokens=sampling.max_tokens,
                        model_path=model_path, ctx=cell.ctx, usage=usage,
                        stats_overrides=stats_overrides[count - 1],
                    )
                    if count == 1:
                        events = [
                            _tool_call_chunk("call_read", "read", {
                                "path": "index.html", "limit": 15,
                            }),
                            *_finish_chunks("tool_calls", usage),
                        ]
                        return 200, "text/event-stream", _sse(events)
                    if count == 2:
                        events = [
                            _tool_call_chunk("call_edit", "edit", {
                                "path": "index.html",
                                "edits": [{"oldText": old_text, "newText": new_text}],
                            }),
                            *_finish_chunks("tool_calls", usage),
                        ]
                        return 200, "text/event-stream", _sse(events)
                    events = [
                        {"choices": [{"index": 0, "delta": {
                            "role": "assistant", "content": "Fixed.",
                        }, "finish_reason": None}]},
                        *_finish_chunks("stop", usage),
                    ]
                    return 200, "text/event-stream", _sse(events)

                self.fake = _FakeInkwell(self.root, responder, model=model_path)
                surface = ServeSurface(
                    binary="/usr/bin/inkwell", model=model_path, sampling=sampling,
                    cell=cell, policy=policy, work_root=self.root, env_extra={},
                    official=True,
                )
                episode = surface.run_pi_episode(self.fake.handle(), "candidate", task, seed)
                self.assertEqual(episode.status, "ok", episode.error)
                self.assertEqual(episode.artifact, task.reference_html)
                self.assertEqual(len(episode.wire_turns), 3)
                errors = _strict_pi_episode_evidence_errors(
                    episode.receipt_dict(),
                    expected_seed=seed,
                    sampling_spec=sampling,
                    expected_cell={
                        "effort": cell.effort, "ctx": cell.ctx, "kv_mode": cell.kv_mode,
                    },
                    checkpoint_path=checkpoint_path,
                )
                self.assertEqual(errors, [])
                self.fake.close()
                self.fake = None

    def test_malformed_or_unrecognized_sse_tool_call_is_not_forwarded(self):
        cases = [
            ("malformed-id", "bad id", "read", "malformed_tool_call"),
            ("unrecognized-tool", "call_1", "bash", "disallowed_tool"),
            ("missing-name", "call_1", None, "malformed_tool_call"),
        ]
        for name, call_id, tool_name, category in cases:
            with self.subTest(name=name):
                if self.fake is not None:
                    self.fake.close()
                    self.fake = None
                self.workspace.joinpath("index.html").write_text(
                    "<!DOCTYPE html>\n<html><body><p>hello</p></body></html>\n",
                    encoding="utf-8",
                )

                def responder(body, handler, call_id=call_id, tool_name=tool_name):
                    delta_call = {
                        "index": 0,
                        "id": call_id,
                        "type": "function",
                        "function": {"arguments": "{\"path\":\"index.html\"}"},
                    }
                    if tool_name is not None:
                        delta_call["function"]["name"] = tool_name
                    events = [
                        {"choices": [{"index": 0, "delta": {
                            "role": "assistant", "tool_calls": [delta_call],
                        }, "finish_reason": None}]},
                        *_finish_chunks("tool_calls", {
                            "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2,
                        }),
                    ]
                    return 200, "text/event-stream", _sse(events)

                result = self._run(responder, timeout=10.0)
                self.assertFalse(result.ok)
                self.assertIn(result.error["category"], (category, "malformed_tool_call",
                                                         "disallowed_tool", "stream_error"))
                self.assertEqual(result.tool_events, [])
                self.assertEqual(len(result.requests), 1)
                response = result.requests[0]["response"]
                self.assertEqual(response["tool_calls"], [])
                self.assertFalse(response["terminal_ok"])
                self.assertIsNotNone(response.get("error"))
                self.assertEqual(result.artifact, None)

    def test_missing_sse_usage_or_done_fails_closed(self):
        def missing_usage(body, handler):
            events = [
                {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "Done."},
                              "finish_reason": None}]},
                *_finish_chunks("stop", None),
            ]
            return 200, "text/event-stream", _sse(events)

        result = self._run(missing_usage)
        self.assertFalse(result.ok)
        self.assertEqual(result.status, "error")
        self.assertIsNone(result.artifact)
        self.assertIn(result.error["category"], ("stream_error", "chat_contract"))

        self.fake.close()
        self.fake = None
        self.workspace.joinpath("index.html").write_text(
            "<!DOCTYPE html>\n<html><body><p>hello</p></body></html>\n", encoding="utf-8"
        )

        def missing_done(body, handler):
            payloads = [
                {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "Done."},
                              "finish_reason": None}]},
                *_finish_chunks("stop", {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}),
            ]
            return 200, "text/event-stream", "".join(
                "data: " + json.dumps(item) + "\n\n" for item in payloads
            ).encode("utf-8")

        result = self._run(missing_done)
        self.assertFalse(result.ok)
        self.assertEqual(result.error["category"], "stream_error")

    def test_timeout_kills_pi_and_is_reported_with_monotonic_time(self):
        def slow(body, handler):
            handler.server.stop_event.wait(30)  # type: ignore[attr-defined]
            return 500, "slow", b""

        # Attach an event so teardown unblocks the sleeping handler promptly.
        self.fake = _FakeInkwell(self.root, slow)
        self.fake.server.stop_event = threading.Event()
        try:
            result = run_pi(
                _FakeHandle(self.fake.socket_path), self.workspace,
                "Fix index.html", seed=42, max_tokens=96, timeout=2.5,
                max_output_bytes=262144,
            )
        finally:
            self.fake.server.stop_event.set()
        self.assertFalse(result.ok)
        self.assertEqual(result.error["category"], "timeout")
        self.assertGreater(result.elapsed_ms, 1000.0)
        self.assertLess(result.elapsed_ms, 15000.0)


if __name__ == "__main__":
    unittest.main()
