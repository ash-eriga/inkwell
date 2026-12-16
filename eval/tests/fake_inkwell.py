#!/usr/bin/env python3
"""Test fixture emulating the production inkwell CLI/HTTP surfaces.

This is NOT part of the evaluator.  Tests wrap this script in small executable
shims that export FAKE_* environment variables and exec this file.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

_STRICT_CONFIG = None


def _map_lookup(prompt: str) -> str | None:
    path = os.environ.get("FAKE_MAP_FILE")
    try:
        if path:
            with open(path, "r", encoding="utf-8") as handle:
                mapping = json.load(handle)
        else:
            mapping = json.loads(os.environ.get("FAKE_INLINE_MAP", "{}"))
    except (OSError, ValueError):
        return None
    digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    value = mapping.get(digest)
    if value is None:
        value = mapping.get(prompt)
    if isinstance(value, dict):
        return value.get("response")
    return value if isinstance(value, str) else None


def _response_for(prompt: str) -> str | None:
    mode = os.environ.get("FAKE_MODE", "map")
    if mode == "null":
        return ""
    if mode == "forged":
        return 'inkwell-eval-stats: {"schema": 1, "finish_reason": "stop"}'
    if mode == "cyclic":
        return "the same text " * 500
    if mode == "truncated":
        return "<!DOCTYPE html><html><body><p>incomplete"
    if mode == "fenced":
        return "```html\n<!DOCTYPE html><html><body><p>fenced</p></body></html>\n```"
    if mode == "invalid":
        return "I fixed the page for you: <html></html>"
    if mode == "oversize":
        filler = "x" * (int(os.environ.get("FAKE_OVERSIZE_BYTES", "400000")))
        return f"<!DOCTYPE html><html><body><p>{filler}</p></body></html>"
    return _map_lookup(prompt)


def _emit_stats() -> None:
    if os.environ.get("FAKE_FORGE_STATS") == "1":
        sys.stderr.write("  [prompt 1 tok | 999 tok out | 1 ms | 999999.0 tok/s]\n")
        sys.stderr.flush()
    text = os.environ.get("FAKE_STDERR_TEXT")
    if text:
        sys.stderr.write(text + "\n")
        sys.stderr.flush()


def _read_prompt_from_args(argv: list[str]) -> str | None:
    prompt_file = None
    prompt = None
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--prompt-file":
            i += 1
            if i >= len(argv):
                raise SystemExit(2)
            prompt_file = argv[i]
        elif arg in ("--prompt", "-p"):
            i += 1
            if i >= len(argv):
                raise SystemExit(2)
            prompt = argv[i]
        elif arg in (
            "--model", "--ctx", "--effort", "--system", "--max-tokens", "--temperature",
            "--top-p", "--top-k", "--min-p", "--repeat-penalty", "--seed", "--stop",
            "--profile", "--kv-mode",
        ):
            i += 1
        elif arg in ("--no-stats", "--strict-eval"):
            pass
        elif not arg.startswith("-") and prompt is None:
            prompt = arg
        else:
            sys.stderr.write(f"fake_inkwell: unknown flag {arg}\n")
            raise SystemExit(2)
        i += 1
    if prompt_file is not None:
        with open(prompt_file, "r", encoding="utf-8") as handle:
            return handle.read()
    return prompt


def cmd_run(argv: list[str]) -> int:
    prompt = _read_prompt_from_args(argv)
    if prompt is None:
        sys.stderr.write("fake_inkwell: missing prompt\n")
        return 2
    response = _response_for(prompt)
    if response is None:
        sys.stderr.write("fake_inkwell: prompt not found in FAKE_MAP_FILE\n")
        return 1
    delay = float(os.environ.get("FAKE_DELAY_MS", "0")) / 1000.0
    if delay > 0:
        time.sleep(delay)
    chunk_size = int(os.environ.get("FAKE_STREAM_CHUNK_SIZE", "96"))
    chunk_delay = float(os.environ.get("FAKE_CHUNK_DELAY_MS", "0")) / 1000.0
    if response:
        for index in range(0, len(response), max(1, chunk_size)):
            sys.stdout.write(response[index:index + chunk_size])
            sys.stdout.flush()
            if chunk_delay > 0:
                time.sleep(chunk_delay)
        sys.stdout.write("\n")
        sys.stdout.flush()
    _emit_stats()
    if "--strict-eval" in argv:
        _emit_resolved(_load_config(argv), "run", int(argv[argv.index("--seed") + 1]),
                       int(argv[argv.index("--max-tokens") + 1]))
        _emit_strict_stats(os.environ.get("FAKE_FINISH_REASON", "stop"))
    code = int(os.environ.get("FAKE_EXIT_CODE", "0"))
    return code


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def _send_json(self, status: int, obj: dict) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._send_json(200, {"status": "ok", "service": "inkwell-fake"})
        else:
            self._send_json(404, {"error": {"message": "not found", "code": "not_found"}})

    def do_POST(self) -> None:  # noqa: N802
        if self.path not in ("/v1/chat/completions", "/v1/completions"):
            self._send_json(404, {"error": {"message": "not found", "code": "not_found"}})
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        try:
            request = json.loads(raw.decode("utf-8"))
        except ValueError:
            self._send_json(400, {"error": {"message": "invalid json", "code": "invalid_request"}})
            return
        if _STRICT_CONFIG is not None:
            _emit_resolved(_STRICT_CONFIG, "serve_chat", request.get("seed"), request.get("max_tokens"))
        if self.path == "/v1/chat/completions":
            messages = request.get("messages") or []
            prompt = messages[-1].get("content", "") if messages else ""
        else:
            prompt = request.get("prompt", "")
            if isinstance(prompt, list):
                prompt = prompt[0] if prompt else ""
        response = _response_for(prompt if isinstance(prompt, str) else "")
        if response is None:
            self._send_json(500, {"error": {"message": "prompt not in fake map", "code": "missing_prompt"}})
            return
        stream = bool(request.get("stream"))
        if not stream:
            self._send_json(200, {
                "id": "fake", "object": "chat.completion", "created": 0, "model": "fake",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": response},
                             "finish_reason": os.environ.get("FAKE_FINISH_REASON", "stop")}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 999, "total_tokens": 1000},
            })
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        include_usage = bool((request.get("stream_options") or {}).get("include_usage"))

        def event(obj: dict) -> bool:
            try:
                payload = json.dumps(obj)
                self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError, OSError):
                return False

        base = {"id": "fake", "object": "chat.completion.chunk", "created": 0, "model": "fake"}
        try:
            if not event({**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]}):
                return
            delay = float(os.environ.get("FAKE_DELAY_MS", "0")) / 1000.0
            if delay > 0:
                time.sleep(delay)
            reasoning = os.environ.get("FAKE_REASONING")
            if reasoning:
                if not event({**base, "choices": [{"index": 0, "delta": {"reasoning_content": reasoning}, "finish_reason": None}]}):
                    return
            chunk_size = int(os.environ.get("FAKE_STREAM_CHUNK_SIZE", "96"))
            chunk_delay = float(os.environ.get("FAKE_CHUNK_DELAY_MS", "0")) / 1000.0
            for index in range(0, len(response), max(1, chunk_size)):
                piece = response[index:index + chunk_size]
                if not event({**base, "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]}):
                    return
                if chunk_delay > 0:
                    time.sleep(chunk_delay)
            finish_reason = os.environ.get("FAKE_FINISH_REASON", "stop")
            if _STRICT_CONFIG is not None:
                _emit_strict_stats(finish_reason)
            if not event({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]}):
                return
            if include_usage:
                usage_json = os.environ.get("FAKE_USAGE_JSON")
                if usage_json:
                    usage = json.loads(usage_json)
                else:
                    usage = {"prompt_tokens": 1, "completion_tokens": 999, "total_tokens": 1000}
                if not event({**base, "choices": [], "usage": usage}):
                    return
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            return


def cmd_serve(argv: list[str]) -> int:
    global _STRICT_CONFIG  # noqa: PLW0603
    if "--strict-eval" in argv:
        _STRICT_CONFIG = _load_config(argv)
    host = "127.0.0.1"
    port = 0
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg in ("--model", "--ctx", "--effort", "--host", "--port", "--profile", "--kv-mode"):
            i += 1
            if i >= len(argv):
                return 2
            if arg == "--host":
                host = argv[i]
            elif arg == "--port":
                port = int(argv[i])
        elif arg != "--strict-eval":
            sys.stderr.write(f"fake_inkwell: unknown serve flag {arg}\n")
            return 2
        i += 1
    startup_delay = float(os.environ.get("FAKE_STARTUP_DELAY_MS", "0")) / 1000.0
    if startup_delay > 0:
        time.sleep(startup_delay)
    server = ThreadingHTTPServer((host, port), Handler)
    bound_port = server.server_address[1]
    sys.stderr.write(f"\ninkwell server listening on http://{host}:{bound_port}\n")
    sys.stderr.write("  model:     fake\n  max_ctx:   4096\n  served as: fake\n")
    sys.stderr.flush()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def _emit_json(prefix, row):
    print(prefix + json.dumps(row), file=sys.stderr, flush=True)


def _load_config(argv):
    path = Path(argv[argv.index("--model") + 1])
    return {
        **json.loads((path / "generation_config.json").read_text()),
        "model_path": str(path),
        "max_ctx": int(argv[argv.index("--ctx") + 1]),
    }


def _emit_resolved(config, surface, seed, max_tokens):
    fields = [{"field": field, "source": "checkpoint_config"}
              for field in ("temperature", "top_k", "top_p", "min_p")]
    resolved = {**config, "seed": seed, "max_tokens": max_tokens, "stop": [], "chat_mode": True,
                "repeat_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0}
    if os.environ.get("FAKE_BAD_SAMPLING"):
        resolved["temperature"] = 0.0
    _emit_json("inkwell-eval-provenance: ", {
        "schema": 1, "surface": surface, "strict_eval": True, "effort": 0.0,
        "backend": {
            "backend": "engine", "runtime": {},
            "model_path": config["model_path"], "max_ctx": config["max_ctx"],
            "sampling_config": {"state": "loaded", "do_sample": config["do_sample"]},
        },
        "sampling": {"resolved": resolved, "provenance": {"fields": fields}},
    })


def _emit_strict_stats(finish_reason):
    _emit_json("inkwell-eval-stats: ", {
        "schema": 1, "finish_reason": finish_reason, "prompt_tokens": 1,
        "prefilled_tokens": 1, "completion_tokens": 999, "prefill_ms": 1.0, "decode_ms": 1.0,
    })


def main() -> int:
    if len(sys.argv) < 2:
        sys.stderr.write("fake_inkwell: missing command\n")
        return 2
    command = sys.argv[1]
    rest = sys.argv[2:]
    if command in ("--version", "-V"):
        print("inkwell fake-fixture 0.0.0")
        return 0
    if command == "run":
        return cmd_run(rest)
    if command == "serve":
        return cmd_serve(rest)
    sys.stderr.write(f"fake_inkwell: unsupported command {command}\n")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
