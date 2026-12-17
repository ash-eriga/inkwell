"""Black-box production surfaces: `inkwell run --prompt-file` and `inkwell serve`.

No internal engine code is imported or executed.  Every episode is timed by the
parent process with a monotonic clock; self-reported timings or usage from the
candidate are recorded only as untrusted diagnostics.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypedDict

from . import WARMUP_TIMEOUT_S
from .tasks import Task
from .sandbox import SandboxUnavailable, UnixHttpConnection, checkpoint_mount, official_command

WARMUP_MAX_TOKENS = 12


class WarmupEvidence(TypedDict):
    elapsed_ms: float
    status: Literal["ok", "error"]
    timeout_s: float
    error: dict[str, Any] | None


_WARMUP_DOMAINS = (
    "classical architecture",
    "tidal pools",
    "sourdough baking",
    "paper folding",
    "glacier geology",
    "jazz harmony",
    "botanical gardens",
    "sailing knots",
)


def _warmup_prompt() -> str:
    entropy = os.urandom(16)
    domain = _WARMUP_DOMAINS[int.from_bytes(entropy[:2], "big") % len(_WARMUP_DOMAINS)]
    nonce = entropy[2:].hex()
    return (
        f"Warmup request {nonce}. Reply with one short plain-text sentence about {domain}. "
        "Do not use tools and do not include markup."
    )


class ArtifactError(Exception):
    """A response failed the strict HTML artifact contract."""

    def __init__(self, category: str, message: str):
        super().__init__(message)
        self.category = category
        self.message = message


class SurfaceError(Exception):
    """A surface transport or start-up failure."""

    def __init__(self, category: str, message: str):
        super().__init__(message)
        self.category = category
        self.message = message


_DOCTYPE_RE = re.compile(r"^<!DOCTYPE\s+html\b", re.IGNORECASE)
_END_RE = re.compile(r"</html>\s*$", re.IGNORECASE)
_DOCTYPE_COUNT_RE = re.compile(r"<!DOCTYPE\s+html\b", re.IGNORECASE)
_STATS_RE = re.compile(
    r"\[prompt\s+(\d+)\s+tok\s*\|\s*(\d+)\s+tok out\s*\|\s*(\d+(?:\.\d+)?)\s*ms\s*\|\s*"
    r"(\d+(?:\.\d+)?)\s+tok/s\]"
)
_LISTEN_RE = re.compile(r"http://([^\s]+)")


def parse_artifact(text: str, max_bytes: int) -> str:
    """Validate and normalise one strict full-HTML response artifact."""
    if not isinstance(text, str):
        raise ArtifactError("invalid_artifact", "response content is not text")
    if not text.strip():
        raise ArtifactError("empty_response", "response is empty")
    raw_size = len(text.encode("utf-8", errors="replace"))
    if raw_size > max_bytes:
        raise ArtifactError("too_large", f"response is {raw_size} bytes, limit is {max_bytes}")
    stripped = text.strip()
    if stripped.startswith("```"):
        raise ArtifactError("invalid_artifact", "markdown fences are not allowed")
    if not _DOCTYPE_RE.match(stripped):
        raise ArtifactError("invalid_artifact", "response must start with <!DOCTYPE html>")
    if not _END_RE.search(stripped):
        raise ArtifactError("incomplete_artifact", "response does not end with </html>")
    if len(_DOCTYPE_COUNT_RE.findall(stripped)) != 1:
        raise ArtifactError("invalid_artifact", "response must contain exactly one HTML document")
    return stripped


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def seed_for_index(seed_base: int, index: int) -> int:
    return (int(seed_base) + int(index)) & 0xFFFFFFFF


def format_float(value: float) -> str:
    return format(float(value), ".9g")


@dataclass(frozen=True)
class CellSpec:
    name: str
    profile: str | None
    ctx: int
    effort: str
    kv_mode: str | None


@dataclass(frozen=True)
class SamplingSpec:
    temperature: float
    top_p: float
    top_k: int
    min_p: float
    max_tokens: int
    seed_base: int
    stop: tuple[str, ...] = ()


@dataclass(frozen=True)
class PolicySpec:
    timeout_s: float = 120.0
    max_output_bytes: int = 256 * 1024
    server_startup_timeout_s: float = 240.0
    serve_tasks_per_round: int | None = None


@dataclass
class Episode:
    variant: str
    task_id: str
    seed: int
    status: str = "ok"  # "ok" or "error"
    error: dict[str, Any] | None = None
    artifact: str | None = None
    elapsed_ms: float | None = None
    ttft_visible_ms: float | None = None
    ttft_reasoning_ms: float | None = None
    output_bytes: int = 0
    output_sha256: str | None = None
    artifact_sha256: str | None = None
    finish_reason: str | None = None
    usage_reported: dict[str, Any] | None = None
    stream_stats: dict[str, Any] = field(default_factory=dict)
    stderr_excerpt: str | None = None
    exit_code: int | None = None
    candidate_reported_stats: dict[str, Any] | None = None
    request_provenance: dict[str, Any] | None = None
    session_id: str | None = None
    agent_proof: dict[str, Any] | None = None
    wire_turns: list[dict[str, Any]] = field(default_factory=list)

    def receipt_dict(self) -> dict[str, Any]:
        record = {
            "variant": self.variant,
            "task_id": self.task_id,
            "seed": self.seed,
            "status": self.status,
            "error": self.error,
            "elapsed_ms": None if self.elapsed_ms is None else round(self.elapsed_ms, 3),
            "ttft_visible_ms": None if self.ttft_visible_ms is None else round(self.ttft_visible_ms, 3),
            "ttft_reasoning_ms": None if self.ttft_reasoning_ms is None else round(self.ttft_reasoning_ms, 3),
            "output_bytes": self.output_bytes,
            "output_sha256": self.output_sha256,
            "artifact_sha256": self.artifact_sha256,
            "finish_reason": self.finish_reason,
            "usage_reported": self.usage_reported,
            "stream_stats": self.stream_stats,
            "stderr_excerpt": self.stderr_excerpt,
            "exit_code": self.exit_code,
            "candidate_reported_stats": self.candidate_reported_stats,
            "request_provenance": self.request_provenance,
            "session_id": self.session_id,
        }
        if self.agent_proof is not None:
            record["agent_proof"] = self.agent_proof
            record["wire_turns"] = self.wire_turns
        return record


def _base_env(home: Path, extra: dict[str, str]) -> dict[str, str]:
    keep = (
        "PATH", "LD_LIBRARY_PATH", "CUDA_HOME", "CUDA_VISIBLE_DEVICES",
        "NVIDIA_VISIBLE_DEVICES", "LANG", "LC_ALL", "TZ",
    )
    env = {key: os.environ[key] for key in keep if key in os.environ}
    home.mkdir(parents=True, exist_ok=True)
    (home / ".config").mkdir(parents=True, exist_ok=True)
    (home / "tmp").mkdir(parents=True, exist_ok=True)
    env["HOME"] = str(home)
    env["XDG_CONFIG_HOME"] = str(home / ".config")
    env["TMPDIR"] = str(home / "tmp")
    # INKWELL_* from the host environment are intentionally not inherited; the
    # manifest is the only source of runtime environment overrides.
    for key, value in extra.items():
        env[str(key)] = str(value)
    return env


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


def _decode_utf8(data: bytes) -> tuple[str | None, str | None]:
    try:
        return data.decode("utf-8"), None
    except UnicodeDecodeError as exc:
        return None, f"invalid UTF-8 output: {exc}"


def _parse_candidate_stats(stderr_text: str) -> dict[str, Any] | None:
    matches = _STATS_RE.findall(stderr_text)
    if not matches:
        return None
    prompt, out, ms, tps = matches[-1]
    return {
        "prompt_tokens": int(prompt),
        "completion_tokens": int(out),
        "decode_ms": float(ms),
        "tok_per_s": float(tps),
        "trusted": False,
        "note": "candidate-reported diagnostic only; never used for scoring",
    }


def _structured_lines(text: str, prefix: str) -> list[dict[str, Any]]:
    records = []
    for line in text.splitlines():
        if line.startswith(prefix):
            try:
                item = json.loads(line[len(prefix):])
            except ValueError:
                continue
            if isinstance(item, dict) and item.get("schema") == 1:
                records.append(item)
    return records


def _matching_provenance(text: str, surface: str, sampling: SamplingSpec,
                         seed: int, cell: CellSpec, model: str) -> dict[str, Any] | None:
    reports = _structured_lines(text, "inkwell-eval-provenance: ")
    effort = {"none": 0.0, "off": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7,
              "high": 0.9, "xhigh": 0.99, "max": 0.99}.get(cell.effort)
    if effort is None:
        effort = float(cell.effort)
    for report in reversed(reports):
        named = report.get("sampling")
        resolved = named.get("resolved") if isinstance(named, dict) else None
        if not isinstance(resolved, dict) or resolved.get("seed") != seed:
            continue
        backend = report.get("backend")
        config = backend.get("sampling_config") if isinstance(backend, dict) else None
        runtime = backend.get("runtime") if isinstance(backend, dict) else None
        expected = {
            "temperature": sampling.temperature, "top_p": sampling.top_p,
            "top_k": sampling.top_k, "min_p": sampling.min_p,
            "max_tokens": sampling.max_tokens, "seed": seed,
        }
        origins = named.get("provenance")
        fields = origins.get("fields") if isinstance(origins, dict) else None
        sources = ({f["field"]: f.get("source") for f in fields
                    if isinstance(f, dict) and isinstance(f.get("field"), str)}
                   if isinstance(fields, list) else {})
        valid = (
            report.get("surface") == surface and report.get("strict_eval") is True
            and _matches_float(report.get("effort"), effort)
            and isinstance(backend, dict) and backend.get("backend") == "engine"
            and backend.get("model_path") == checkpoint_mount(model) and backend.get("max_ctx") == cell.ctx
            and isinstance(config, dict) and config.get("state") == "loaded"
            and config.get("do_sample") is True
            and isinstance(runtime, dict) and (cell.kv_mode is None or runtime.get("kv_mode") == cell.kv_mode)
            and isinstance(fields, list) and len(fields) == 4
            and set(sources) == {"temperature", "top_p", "top_k", "min_p"}
            and all(value in ("checkpoint_config", "engine_default") for value in sources.values())
            and resolved.get("stop") == list(sampling.stop)
            and resolved.get("chat_mode") is True
            and resolved.get("repeat_penalty") == 1.0
            and resolved.get("presence_penalty") == resolved.get("frequency_penalty") == 0.0
            and all(_matches_float(resolved.get(key), value)
                    if key in {"temperature", "top_p", "min_p"}
                    else type(resolved.get(key)) is int and resolved[key] == value
                    for key, value in expected.items())
            and resolved["temperature"] > 0 and 0 < resolved["top_p"] <= 1 and 0 <= resolved["min_p"] < 1
        )
        return {**report, "trusted": False} if valid else None
    return None


def _matches_float(actual: Any, expected: float) -> bool:
    return type(actual) in (int, float) and expected - 1e-6 < actual < expected + 1e-6


_STATS_REQUIRED_KEYS = frozenset({
    "schema", "finish_reason", "prompt_tokens", "prefilled_tokens",
    "completion_tokens", "prefill_ms", "decode_ms",
})
_STATS_OPTIONAL_KEYS = frozenset({"cached_prompt_tokens"})


def _stats_cached_tokens(stats: dict[str, Any]) -> int | None:
    if "cached_prompt_tokens" not in stats:
        return 0
    cached = stats["cached_prompt_tokens"]
    if type(cached) is not int or cached < 0:
        return None
    return cached


def _valid_stats(stats: dict[str, Any], max_tokens: int) -> bool:
    if not isinstance(stats, dict):
        return False
    keys = set(stats)
    if (not _STATS_REQUIRED_KEYS <= keys
            or not keys <= _STATS_REQUIRED_KEYS | _STATS_OPTIONAL_KEYS):
        return False
    finish_reason = stats.get("finish_reason")
    if stats.get("schema") != 1 or not isinstance(finish_reason, str) or not finish_reason:
        return False
    if not all(type(stats.get(key)) is int and stats[key] > 0
               for key in ("prompt_tokens", "completion_tokens")):
        return False
    prompt = stats["prompt_tokens"]
    completion = stats["completion_tokens"]
    prefilled = stats.get("prefilled_tokens")
    cached = _stats_cached_tokens(stats)
    if (completion > max_tokens
            or type(prefilled) is not int or prefilled < 0
            or cached is None
            or prefilled + cached != prompt):
        return False
    return all(type(stats.get(key)) in (int, float) and 0 <= stats[key] < float("inf")
               for key in ("prefill_ms", "decode_ms"))


def _valid_single_turn_stats(stats: dict[str, Any], max_tokens: int) -> bool:
    return (
        _valid_stats(stats, max_tokens)
        and stats.get("cached_prompt_tokens", 0) == 0
    )


def _valid_pi_turn_stats(
    stats: dict[str, Any], max_tokens: int, *, turn_index: int,
    previous_prompt_tokens: int | None,
) -> bool:
    if not _valid_stats(stats, max_tokens):
        return False
    cached = stats.get("cached_prompt_tokens", 0)
    if turn_index == 0:
        return cached == 0
    return (
        type(previous_prompt_tokens) is int
        and previous_prompt_tokens > 0
        and cached <= previous_prompt_tokens
    )


def _usage_matches_stats(usage: dict[str, Any] | None, stats: dict[str, Any]) -> bool:
    return usage is not None and all(
        type(usage.get(key)) is int and usage[key] == value for key, value in (
            ("prompt_tokens", stats["prompt_tokens"]),
            ("completion_tokens", stats["completion_tokens"]),
            ("total_tokens", stats["prompt_tokens"] + stats["completion_tokens"]),
        )
    )


class RunSurface:
    """One-shot `inkwell run --prompt-file` episodes with external timing."""

    surface_name = "run"

    def __init__(self, binary: str, model: str, sampling: SamplingSpec, cell: CellSpec,
                 policy: PolicySpec, work_root: Path, env_extra: dict[str, str], official: bool = False):
        self.binary = binary
        self.model = model
        self.sampling = sampling
        self.cell = cell
        self.policy = policy
        self.work_root = work_root
        self.env_extra = env_extra
        self.official = official

    def _args(self, prompt_file: Path, seed: int) -> list[str]:
        args = [self.binary, "run", "--model", self.model, "--ctx", str(self.cell.ctx),
                "--effort", str(self.cell.effort)]
        if self.cell.profile is not None:
            args += ["--profile", self.cell.profile]
        if self.cell.kv_mode is not None:
            args += ["--kv-mode", self.cell.kv_mode]
        args += [
            "--prompt-file", str(prompt_file),
            "--max-tokens", str(self.sampling.max_tokens),
            "--seed", str(seed),
            "--no-stats",
        ]
        if self.official:
            args += ["--strict-eval"]
        else:
            args += ["--temperature", format_float(self.sampling.temperature),
                     "--top-p", format_float(self.sampling.top_p), "--top-k", str(self.sampling.top_k),
                     "--min-p", format_float(self.sampling.min_p)]
        for stop in self.sampling.stop:
            args += ["--stop", stop]
        return args

    def run_episode(self, variant: str, task: Task, seed: int) -> Episode:
        episode = Episode(variant=variant, task_id=task.id, seed=seed)
        task_dir = Path(tempfile.mkdtemp(prefix="episode-", dir=str(self.work_root)))
        try:
            prompt_file = task_dir / "prompt.txt"
            prompt_file.write_text(task.prompt, encoding="utf-8")
            os.chmod(prompt_file, 0o600)
            env = _base_env(task_dir / "home", self.env_extra)
            args = self._args(prompt_file, seed)

            lock = threading.Lock()
            stdout_buf = bytearray()
            stderr_tail = bytearray()
            stats = {"stdout_total": 0, "stderr_total": 0, "ttft_ns": None, "overflow": False}
            max_bytes = self.policy.max_output_bytes
            stderr_limit = 64 * 1024

            def read_stdout(pipe: Any) -> None:
                fd = pipe.fileno()
                try:
                    while True:
                        chunk = os.read(fd, 65536)
                        if not chunk:
                            break
                        now = time.monotonic()
                        with lock:
                            stats["stdout_total"] += len(chunk)
                            if stats["ttft_ns"] is None:
                                stats["ttft_ns"] = now
                            if stats["stdout_total"] > max_bytes:
                                stats["overflow"] = True
                            elif not stats["overflow"]:
                                stdout_buf.extend(chunk)
                except OSError:
                    pass

            def read_stderr(pipe: Any) -> None:
                fd = pipe.fileno()
                try:
                    while True:
                        chunk = os.read(fd, 65536)
                        if not chunk:
                            break
                        with lock:
                            stats["stderr_total"] += len(chunk)
                            stderr_tail.extend(chunk)
                            if len(stderr_tail) > stderr_limit:
                                del stderr_tail[: len(stderr_tail) - stderr_limit]
                except OSError:
                    pass

            t0 = time.monotonic()
            try:
                proc = subprocess.Popen(
                    official_command(args, self.binary, self.model, task_dir) if self.official else args,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    start_new_session=True,
                    cwd=str(task_dir),
                    env=env,
                    close_fds=True,
                )
            except (OSError, SandboxUnavailable) as exc:
                episode.status = "error"
                episode.error = {"category": "spawn_error", "message": str(exc)}
                episode.elapsed_ms = (time.monotonic() - t0) * 1000.0
                return episode

            stdout_thread = threading.Thread(target=read_stdout, args=(proc.stdout,), daemon=True)
            stderr_thread = threading.Thread(target=read_stderr, args=(proc.stderr,), daemon=True)
            stdout_thread.start()
            stderr_thread.start()

            killed_reason: str | None = None
            deadline = t0 + self.policy.timeout_s
            while True:
                with lock:
                    overflow = stats["overflow"]
                if overflow:
                    killed_reason = "too_large"
                    _kill_process_group(proc)
                    break
                if time.monotonic() >= deadline:
                    killed_reason = "timeout"
                    _kill_process_group(proc)
                    break
                if proc.poll() is not None:
                    break
                time.sleep(0.005)
            if killed_reason is not None:
                end = time.monotonic()
            else:
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    killed_reason = "process_hang"
                    _kill_process_group(proc)
                end = time.monotonic()
            stdout_thread.join(timeout=3)
            stderr_thread.join(timeout=3)
            for pipe in (proc.stdout, proc.stderr):
                try:
                    if pipe is not None:
                        pipe.close()
                except OSError:
                    pass

            with lock:
                stdout_bytes = bytes(stdout_buf)
                stderr_text = bytes(stderr_tail).decode("utf-8", errors="replace")
                total_stdout = stats["stdout_total"]
                stderr_total = stats["stderr_total"]
                ttft_ns = stats["ttft_ns"]

            episode.elapsed_ms = (end - t0) * 1000.0
            if ttft_ns is not None:
                episode.ttft_visible_ms = max(0.0, (ttft_ns - t0) * 1000.0)
            episode.output_bytes = total_stdout
            episode.output_sha256 = hashlib.sha256(stdout_bytes).hexdigest() if stdout_bytes else None
            episode.stderr_excerpt = stderr_text[-4000:] if stderr_text else None
            episode.exit_code = proc.returncode
            episode.stream_stats = {
                "stdout_bytes": total_stdout,
                "stderr_bytes": stderr_total,
                "stderr_sha256": hashlib.sha256(stderr_text.encode("utf-8", errors="replace")).hexdigest() if stderr_text else None,
                "self_reported_stats_present": bool(_STATS_RE.search(stderr_text)),
            }
            episode.candidate_reported_stats = _parse_candidate_stats(stderr_text)

            if killed_reason == "too_large":
                episode.status = "error"
                episode.error = {
                    "category": "too_large",
                    "message": f"stdout exceeded {max_bytes} bytes ({total_stdout} bytes read)",
                }
                return episode
            if killed_reason == "timeout":
                episode.status = "error"
                episode.error = {
                    "category": "timeout",
                    "message": f"episode exceeded {self.policy.timeout_s}s",
                }
                return episode
            if killed_reason == "process_hang":
                episode.status = "error"
                episode.error = {"category": "process_hang", "message": "process did not exit after stdout closed"}
                return episode
            if proc.returncode != 0:
                episode.status = "error"
                episode.error = {
                    "category": "process_exit",
                    "message": f"inkwell run exited with code {proc.returncode}",
                    "exit_code": proc.returncode,
                    "stderr_excerpt": stderr_text[-1500:],
                }
                return episode

            if self.official:
                reports = _structured_lines(stderr_text, "inkwell-eval-stats: ")
                episode.request_provenance = _matching_provenance(
                    stderr_text, "run", self.sampling, seed, self.cell, self.model)
                if (episode.request_provenance is None or len(reports) != 1
                        or not _valid_single_turn_stats(reports[0], self.sampling.max_tokens)):
                    episode.status = "error"
                    episode.error = {"category": "contract_mismatch", "message": "missing or divergent strict run provenance"}
                    return episode
                episode.candidate_reported_stats = {**reports[0], "trusted": False}
                episode.finish_reason = reports[0].get("finish_reason")
                if episode.finish_reason != "stop":
                    episode.status = "error"
                    episode.error = {"category": "truncated", "message": "one-shot generation did not stop naturally"}
                    return episode

            text, decode_error = _decode_utf8(stdout_bytes)
            if decode_error is not None or text is None:
                episode.status = "error"
                episode.error = {"category": "invalid_artifact", "message": decode_error or "decode error"}
                return episode
            try:
                artifact = parse_artifact(text, max_bytes)
            except ArtifactError as exc:
                episode.status = "error"
                episode.error = {"category": exc.category, "message": exc.message}
                return episode
            episode.artifact = artifact
            episode.artifact_sha256 = hashlib.sha256(artifact.encode("utf-8")).hexdigest()
            return episode
        finally:
            shutil.rmtree(task_dir, ignore_errors=True)


@dataclass
class ServerHandle:
    binary: str
    proc: subprocess.Popen[bytes]
    host: str
    port: int
    startup_ms: float
    session_id: str
    session_dir: Path
    stderr_tail: bytearray
    stderr_total: list[int]
    lock: threading.Lock
    thread: threading.Thread
    stderr_reader: threading.Thread
    endpoint: Path | None = None

    def connect_http(self, timeout: float) -> http.client.HTTPConnection:
        if self.endpoint is not None:
            return UnixHttpConnection(self.endpoint, timeout)
        return http.client.HTTPConnection(self.host, self.port, timeout=timeout)

    def stderr_text(self, since: int = 0) -> str:
        with self.lock:
            first = self.stderr_total[0] - len(self.stderr_tail)
            return bytes(self.stderr_tail[max(0, since - first):]).decode("utf-8", errors="replace")

    def stderr_position(self) -> int:
        with self.lock:
            return self.stderr_total[0]


class ServeSurface:
    """Warm HTTP/SSE server sessions against `inkwell serve`."""

    surface_name = "serve"

    def __init__(self, binary: str, model: str, sampling: SamplingSpec, cell: CellSpec,
                 policy: PolicySpec, work_root: Path, env_extra: dict[str, str], official: bool = False):
        self.binary = binary
        self.model = model
        self.sampling = sampling
        self.cell = cell
        self.policy = policy
        self.work_root = work_root
        self.env_extra = env_extra
        self.official = official

    def _args(self) -> list[str]:
        args = [self.binary, "serve", "--model", self.model, "--host", "127.0.0.1",
                "--port", "0", "--ctx", str(self.cell.ctx), "--effort", str(self.cell.effort)]
        if self.cell.profile is not None:
            args += ["--profile", self.cell.profile]
        if self.cell.kv_mode is not None:
            args += ["--kv-mode", self.cell.kv_mode]
        if self.official:
            args += ["--strict-eval"]
        return args

    def start(self, session_id: str) -> ServerHandle:
        session_dir = Path(tempfile.mkdtemp(prefix="serve-", dir=str(self.work_root)))
        env = _base_env(session_dir / "home", self.env_extra)
        endpoint = session_dir / "http.sock" if self.official else None
        argv = self._args()
        t0 = time.monotonic()
        try:
            proc = subprocess.Popen(
                official_command(argv, self.binary, self.model, session_dir, endpoint) if self.official else argv,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
                cwd=str(session_dir),
                env=env,
                close_fds=True,
            )
        except (OSError, SandboxUnavailable) as exc:
            shutil.rmtree(session_dir, ignore_errors=True)
            raise SurfaceError("spawn_error", f"could not start inkwell serve: {exc}") from exc

        lock = threading.Lock()
        stderr_tail = bytearray()
        stderr_total = [0]
        banner: dict[str, Any] = {"event": threading.Event(), "host": None, "port": None}
        stderr_limit = 128 * 1024

        def read_stderr(pipe: Any) -> None:
            fd = pipe.fileno()
            try:
                while True:
                    chunk = os.read(fd, 16384)
                    if not chunk:
                        break
                    with lock:
                        stderr_total[0] += len(chunk)
                        stderr_tail.extend(chunk)
                        if len(stderr_tail) > stderr_limit:
                            del stderr_tail[: len(stderr_tail) - stderr_limit]
                        if not banner["event"].is_set():
                            match = _LISTEN_RE.search(stderr_tail.decode("utf-8", errors="replace"))
                            if match:
                                address = match.group(1).rstrip(".,")
                                host = address
                                port_text = ""
                                if address.startswith("["):
                                    end = address.find("]")
                                    host = address[1:end] if end != -1 else address
                                    rest = address[end + 1:] if end != -1 else ""
                                    if rest.startswith(":"):
                                        port_text = rest[1:]
                                elif ":" in address:
                                    host, port_text = address.rsplit(":", 1)
                                if port_text.isdigit():
                                    banner["host"] = host
                                    banner["port"] = int(port_text)
                                    banner["event"].set()
            except OSError:
                pass

        def drain_stdout(pipe: Any) -> None:
            fd = pipe.fileno()
            try:
                while os.read(fd, 16384):
                    pass
            except OSError:
                pass

        reader = threading.Thread(target=read_stderr, args=(proc.stderr,), daemon=True)
        out_reader = threading.Thread(target=drain_stdout, args=(proc.stdout,), daemon=True)
        reader.start()
        out_reader.start()

        handle = ServerHandle(
            binary=self.binary, proc=proc, host="127.0.0.1", port=0, startup_ms=0.0,
            session_id=session_id, session_dir=session_dir, stderr_tail=stderr_tail,
            stderr_total=stderr_total, lock=lock, thread=out_reader, stderr_reader=reader,
            endpoint=endpoint,
        )
        deadline = t0 + self.policy.server_startup_timeout_s
        try:
            while True:
                if proc.poll() is not None:
                    raise SurfaceError(
                        "serve_exit",
                        f"inkwell serve exited during startup with code {proc.returncode}: "
                        f"{handle.stderr_text()[-1500:]}",
                    )
                if endpoint is not None or banner["event"].is_set():
                    break
                if time.monotonic() >= deadline:
                    raise SurfaceError(
                        "serve_start_timeout",
                        f"inkwell serve did not print a listening address within "
                        f"{self.policy.server_startup_timeout_s}s",
                    )
                time.sleep(0.01)
            if endpoint is None:
                handle.host = str(banner["host"])
                handle.port = int(banner["port"])
            while True:
                if proc.poll() is not None:
                    raise SurfaceError(
                        "serve_exit",
                        f"inkwell serve exited before health check passed: {handle.stderr_text()[-1500:]}",
                    )
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise SurfaceError(
                        "serve_health_timeout",
                        f"inkwell serve health endpoint did not answer 200 within "
                        f"{self.policy.server_startup_timeout_s}s",
                    )
                conn = handle.connect_http(timeout=min(1.0, remaining))
                timer = None
                try:
                    conn.connect()
                    sock = conn.sock

                    def interrupt_health() -> None:
                        try:
                            if sock is not None:
                                sock.shutdown(socket.SHUT_RDWR)
                        except OSError:
                            pass

                    timer = threading.Timer(max(0.0, deadline - time.monotonic()), interrupt_health)
                    timer.start()
                    conn.request("GET", "/health")
                    with conn.getresponse() as response:
                        now = time.monotonic()
                        if response.status == 200 and now < deadline:
                            handle.startup_ms = (now - t0) * 1000.0
                            return handle
                except (OSError, http.client.HTTPException):
                    pass
                finally:
                    if timer is not None:
                        timer.cancel()
                        timer.join()
                    conn.close()
                time.sleep(min(0.02, max(0.0, deadline - time.monotonic())))
        except Exception:
            self.stop(handle)
            raise

    def stop(self, handle: ServerHandle) -> None:
        _kill_process_group(handle.proc)
        for pipe in (handle.proc.stdout, handle.proc.stderr):
            try:
                if pipe is not None:
                    pipe.close()
            except OSError:
                pass
        handle.stderr_reader.join(timeout=1)
        handle.thread.join(timeout=1)
        shutil.rmtree(handle.session_dir, ignore_errors=True)

    def _request_body(self, prompt: str, seed: int, *, max_tokens: int | None = None,
                      strict_shape: bool = False) -> bytes:
        payload: dict[str, Any] = {
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": self.sampling.max_tokens if max_tokens is None else int(max_tokens),
            "seed": seed,
        }
        if not self.official and not strict_shape:
            payload.update(temperature=self.sampling.temperature, top_p=self.sampling.top_p,
                           top_k=self.sampling.top_k, min_p=self.sampling.min_p)
        if self.sampling.stop:
            payload["stop"] = list(self.sampling.stop)
        return json.dumps(payload).encode("utf-8")

    def warmup(self, handle: ServerHandle, seed: int) -> WarmupEvidence:
        """Send one short unrelated streaming chat request to warm the server."""
        timeout_s = float(WARMUP_TIMEOUT_S)
        sampling = SamplingSpec(
            temperature=self.sampling.temperature,
            top_p=self.sampling.top_p,
            top_k=self.sampling.top_k,
            min_p=self.sampling.min_p,
            max_tokens=WARMUP_MAX_TOKENS,
            seed_base=self.sampling.seed_base,
            stop=self.sampling.stop,
        )
        started = time.monotonic()
        episode = self._run_chat_episode(
            handle,
            variant="warmup",
            task_id="warmup",
            prompt=_warmup_prompt(),
            seed=seed,
            max_tokens=WARMUP_MAX_TOKENS,
            timeout_s=timeout_s,
            sampling=sampling,
            strict_body=True,
            warmup=True,
            text_case=None,
        )
        measured = (time.monotonic() - started) * 1000.0
        error = episode.error
        if error is None and measured >= timeout_s * 1000.0:
            error = {"category": "timeout", "message": f"warmup exceeded {timeout_s}s"}
        return {
            "elapsed_ms": round(measured, 3),
            "status": "error" if error is not None else "ok",
            "timeout_s": timeout_s,
            "error": error,
        }

    def run_pi_episode(self, handle: ServerHandle, variant: str, task: Task, seed: int) -> Episode:
        from .pi_agent import run_pi
        from .pi_workload import workspace_files

        stderr_start = handle.stderr_position()
        with tempfile.TemporaryDirectory(prefix="pi-work-", dir=self.work_root) as temporary:
            work = Path(temporary)
            for name, content in workspace_files(task).items():
                (work / name).write_text(content, encoding="utf-8")
            result = run_pi(
                handle, work, task.prompt, seed=seed, max_tokens=self.sampling.max_tokens,
                timeout=self.policy.timeout_s, max_output_bytes=self.policy.max_output_bytes,
            )
        calls = result.tool_events
        episode = Episode(
            variant=variant, task_id=task.id, seed=seed, status=result.status,
            error=result.error, elapsed_ms=result.elapsed_ms, session_id=handle.session_id,
            finish_reason=result.finish_reason, exit_code=result.exit_code,
            stderr_excerpt=result.stderr_excerpt, output_bytes=result.output_bytes,
            output_sha256=result.output_sha256, stream_stats=result.stream_stats,
            agent_proof={"version": result.pi_version, "tools": calls},
            wire_turns=result.requests,
        )
        if not result.ok:
            return episode

        def fail(category: str, message: str) -> Episode:
            episode.status = "error"
            episode.error = {"category": category, "message": message}
            return episode

        responses = [turn["response"] for turn in result.requests]
        if ([r["finish_reason"] for r in responses] != ["tool_calls", "tool_calls", "stop"]
                or [event.get("toolName") for event in calls] != ["read", "edit"]
                or not all(event.get("isError") is False for event in calls)
                or not result.assistant_messages
                or not (result.assistant_messages[-1].get("text_excerpt") or "").strip()):
            return fail("agent_roundtrip", "expected a successful read, edit, and natural final answer")
        for index, call in enumerate(calls):
            args = call.get("args", {})
            outgoing = responses[index]["tool_calls"]
            replay = result.requests[index + 1]["request"]["tool_call_associations"]
            if (not isinstance(args, dict)
                    or args.get("path") not in ("index.html", "./index.html", "/workspace/index.html")
                    or (index == 1 and args.get("edit_count") != 1)
                    or len(outgoing) != 1
                    or (outgoing[0]["id"], outgoing[0]["name"]) != (call["toolCallId"], call["toolName"])
                    or not any((row["tool_call_id"], row["name"]) == (call["toolCallId"], call["toolName"])
                               for row in replay)):
                return fail("agent_roundtrip", "tool execution must match its wire call and replay on index.html")
        keys = ("prompt_tokens", "completion_tokens", "total_tokens")
        episode.usage_reported = {key: sum(r["usage"][key] for r in responses) for key in keys}
        if self.official:
            stderr = handle.stderr_text(stderr_start)
            reports = _structured_lines(stderr, "inkwell-eval-provenance: ")
            stats = _structured_lines(stderr, "inkwell-eval-stats: ")
            encoded = [json.dumps(report) for report in reports]
            provenances = [
                _matching_provenance("inkwell-eval-provenance: " + report,
                                     "serve_chat", self.sampling, seed, self.cell, self.model)
                for report in encoded
            ]
            if (len(provenances) != len(responses) or len(stats) != len(responses)
                    or any(p is None for p in provenances)):
                return fail("contract_mismatch", "missing or divergent strict Pi turn provenance")
            previous_prompt_tokens: int | None = None
            for index, (turn, server_stats, provenance) in enumerate(
                    zip(episode.wire_turns, stats, provenances, strict=True)):
                if (server_stats.get("finish_reason") != "stop"
                        or not _valid_pi_turn_stats(
                            server_stats, self.sampling.max_tokens,
                            turn_index=index,
                            previous_prompt_tokens=previous_prompt_tokens,
                        )
                        or not _usage_matches_stats(turn["response"]["usage"], server_stats)):
                    return fail("contract_mismatch", "Pi turn usage diverges from strict server stats")
                previous_prompt_tokens = server_stats["prompt_tokens"]
                turn["request_provenance"] = provenance
                turn["candidate_reported_stats"] = {**server_stats, "trusted": False}
            episode.request_provenance = provenances[-1]
            episode.stream_stats["usage_matches_reported_stats"] = True
        try:
            episode.artifact = parse_artifact(result.artifact or "", self.policy.max_output_bytes)
        except ArtifactError as exc:
            return fail(exc.category, exc.message)
        episode.artifact_sha256 = hashlib.sha256(episode.artifact.encode("utf-8")).hexdigest()
        return episode

    def run_episode(self, handle: ServerHandle, variant: str, task: Task, seed: int) -> Episode:
        return self._run_chat_episode(
            handle,
            variant=variant,
            task_id=task.id,
            prompt=task.prompt,
            seed=seed,
            max_tokens=self.sampling.max_tokens,
            timeout_s=self.policy.timeout_s,
            sampling=self.sampling,
            strict_body=False,
            warmup=False,
            text_case=task.text_case,
        )

    def _run_chat_episode(
        self,
        handle: ServerHandle,
        *,
        variant: str,
        task_id: str,
        prompt: str,
        seed: int,
        max_tokens: int,
        timeout_s: float,
        sampling: SamplingSpec,
        strict_body: bool,
        warmup: bool,
        text_case: Any,
    ) -> Episode:
        episode = Episode(variant=variant, task_id=task_id, seed=seed, session_id=handle.session_id)
        if handle.proc.poll() is not None:
            episode.status = "error"
            episode.error = {
                "category": "serve_exited",
                "message": f"server exited with code {handle.proc.returncode} before request",
                "stderr_excerpt": handle.stderr_text()[-1500:],
            }
            return episode

        body = self._request_body(prompt, seed, max_tokens=max_tokens, strict_shape=strict_body)
        stderr_start = handle.stderr_position()
        max_bytes = self.policy.max_output_bytes
        timeout = timeout_s
        conn = handle.connect_http(timeout=timeout)
        chunk_bytes = bytearray()
        content_chunks = 0
        reasoning_chunks = 0
        sse_events = 0
        usage_reported: dict[str, Any] | None = None
        finish_reason: str | None = None
        ttft_visible: float | None = None
        last_visible: float | None = None
        ttft_reasoning: float | None = None
        done_sentinel = False
        saw_visible_text = False
        error: dict[str, Any] | None = None
        headers_received_ms: float | None = None
        watchdog: threading.Timer | None = None

        t0 = time.monotonic()
        deadline = t0 + timeout
        try:
            conn.connect()
            peer = conn.sock

            def interrupt() -> None:
                try:
                    if peer is not None:
                        peer.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

            watchdog = threading.Timer(max(0.0, deadline - time.monotonic()), interrupt)
            watchdog.start()
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=body,
                headers={"Content-Type": "application/json", "Accept": "text/event-stream",
                         "Connection": "close"},
            )
            resp = conn.getresponse()
            headers_received_ms = (time.monotonic() - t0) * 1000.0
            if resp.status != 200:
                raw = resp.read(64 * 1024)
                message = raw.decode("utf-8", errors="replace")[:1500]
                code = None
                try:
                    parsed = json.loads(raw)
                    err = parsed.get("error") if isinstance(parsed, dict) else None
                    if isinstance(err, dict):
                        message = str(err.get("message", message))[:1500]
                        code = err.get("code")
                except (ValueError, UnicodeDecodeError):
                    pass
                error = {
                    "category": "http_error",
                    "status": resp.status,
                    "code": code,
                    "message": message,
                }
            else:
                ctype = resp.getheader("Content-Type", "")
                if "text/event-stream" not in ctype:
                    error = {
                        "category": "stream_error",
                        "message": f"expected text/event-stream, got {ctype!r}",
                    }
                else:
                    while True:
                        if time.monotonic() >= deadline:
                            error = {"category": "timeout", "message": f"stream exceeded {timeout}s"}
                            break
                        remaining = max(0.05, deadline - time.monotonic())
                        try:
                            sock = getattr(conn, "sock", None)
                            if sock is not None:
                                sock.settimeout(remaining)
                            elif resp.fp is not None and hasattr(resp.fp, "raw"):
                                raw_sock = getattr(resp.fp.raw, "_sock", None)
                                if raw_sock is not None:
                                    raw_sock.settimeout(remaining)
                        except OSError:
                            pass
                        line = resp.readline(6 * max_bytes + 4097)
                        if not line:
                            break
                        if len(line) > 6 * max_bytes + 4096:
                            error = {"category": "too_large", "message": "SSE event exceeded the wire limit"}
                            break
                        stripped = line.strip()
                        if not stripped:
                            continue
                        if not stripped.startswith(b"data:"):
                            continue
                        data = stripped[5:].strip()
                        if data == b"[DONE]":
                            done_sentinel = True
                            break
                        try:
                            obj = json.loads(data)
                        except (ValueError, UnicodeDecodeError) as exc:
                            error = {"category": "stream_error", "message": f"invalid SSE JSON: {exc}"}
                            break
                        sse_events += 1
                        if isinstance(obj, dict) and obj.get("error") is not None:
                            err = obj.get("error")
                            if isinstance(err, dict):
                                error = {
                                    "category": "stream_error",
                                    "code": err.get("code"),
                                    "message": str(err.get("message", "stream error"))[:1500],
                                }
                            else:
                                error = {"category": "stream_error", "message": str(err)[:1500]}
                            break
                        if isinstance(obj, dict) and isinstance(obj.get("usage"), dict) and usage_reported is None:
                            usage_reported = obj["usage"]
                        choices = obj.get("choices") if isinstance(obj, dict) else None
                        if not isinstance(choices, list):
                            continue
                        for choice in choices:
                            if not isinstance(choice, dict):
                                continue
                            if choice.get("finish_reason") is not None:
                                finish_reason = str(choice["finish_reason"])
                            delta = choice.get("delta")
                            if not isinstance(delta, dict):
                                continue
                            content = delta.get("content")
                            if isinstance(content, str) and content != "":
                                nonempty = bool(content.strip())
                                if nonempty:
                                    saw_visible_text = True
                                if nonempty and (warmup or text_case is not None):
                                    last_visible = (time.monotonic() - t0) * 1000.0
                                    if ttft_visible is None:
                                        ttft_visible = last_visible
                                elif not warmup and text_case is None:
                                    last_visible = (time.monotonic() - t0) * 1000.0
                                    if ttft_visible is None:
                                        ttft_visible = last_visible
                                content_chunks += 1
                                chunk_bytes.extend(content.encode("utf-8"))
                                if len(chunk_bytes) > max_bytes:
                                    error = {
                                        "category": "too_large",
                                        "message": f"response exceeded {max_bytes} bytes",
                                    }
                                    break
                            reasoning = delta.get("reasoning_content")
                            if isinstance(reasoning, str) and reasoning != "":
                                if ttft_reasoning is None:
                                    ttft_reasoning = (time.monotonic() - t0) * 1000.0
                                reasoning_chunks += 1
                        if error is not None:
                            break
                    if error is None and not done_sentinel:
                        error = {"category": "stream_error", "message": "stream ended without [DONE]"}
                    if error is None and finish_reason is None:
                        error = {"category": "stream_error", "message": "stream ended without finish_reason"}
        except TimeoutError:
            error = {"category": "timeout", "message": f"request timed out after {timeout}s"}
        except (OSError, http.client.HTTPException) as exc:
            error = {"category": "connection_error", "message": str(exc)}
        finally:
            end = time.monotonic()
            if watchdog is not None:
                watchdog.cancel()
                watchdog.join()
            try:
                conn.close()
            except OSError:
                pass

        if end >= deadline:
            error = {"category": "timeout", "message": f"request exceeded {timeout}s"}
        episode.elapsed_ms = (end - t0) * 1000.0
        episode.ttft_visible_ms = ttft_visible
        episode.ttft_reasoning_ms = ttft_reasoning
        episode.output_bytes = len(chunk_bytes)
        episode.finish_reason = finish_reason
        episode.usage_reported = usage_reported
        episode.stream_stats = {
            "sse_events": sse_events,
            "content_chunks": content_chunks,
            "reasoning_chunks": reasoning_chunks,
            "headers_ms": None if headers_received_ms is None else round(headers_received_ms, 3),
            "usage_reported_trusted": False,
            "chunks_are_not_tokens": True,
        }
        if text_case is not None or warmup:
            episode.stream_stats["last_visible_ms"] = (
                round(last_visible, 3) if last_visible is not None else None
            )
        if error is not None:
            episode.status = "error"
            episode.error = error
            episode.output_sha256 = hashlib.sha256(bytes(chunk_bytes)).hexdigest() if chunk_bytes else None
            return episode
        if warmup:
            if finish_reason not in ("stop", "length"):
                episode.status = "error"
                episode.error = {"category": "truncated", "message": f"unexpected finish_reason={finish_reason}"}
                return episode
        elif finish_reason != "stop" and (self.official or finish_reason == "length"):
            episode.status = "error"
            episode.error = {"category": "truncated", "message": f"unexpected finish_reason={finish_reason}"}
            return episode
        if self.official:
            until = min(time.monotonic() + 0.2, deadline) if warmup else time.monotonic() + 0.2
            while True:
                stderr_text = handle.stderr_text(stderr_start)
                episode.request_provenance = _matching_provenance(
                    stderr_text, "serve_chat", sampling, seed, self.cell, self.model)
                stats_records = _structured_lines(stderr_text, "inkwell-eval-stats: ")
                if episode.request_provenance is not None and stats_records:
                    break
                if time.monotonic() >= until:
                    episode.status = "error"
                    episode.error = {"category": "contract_mismatch", "message": "missing or divergent strict serve provenance"}
                    return episode
                time.sleep(0.005)
            stats = stats_records[-1]
            episode.candidate_reported_stats = {**stats, "trusted": False}
            if (stats.get("finish_reason") != finish_reason
                    or not _valid_single_turn_stats(stats, max_tokens)
                    or not _usage_matches_stats(usage_reported, stats)):
                episode.status = "error"
                episode.error = {"category": "contract_mismatch", "message": "SSE finish or usage diverges from strict stats"}
                return episode
            if warmup and finish_reason == "length" and stats.get("completion_tokens") != max_tokens:
                episode.status = "error"
                episode.error = {"category": "contract_mismatch", "message": "warmup cap completion did not reach the token cap"}
                return episode
            episode.stream_stats["usage_matches_reported_stats"] = True
        raw = bytes(chunk_bytes)
        episode.output_sha256 = hashlib.sha256(raw).hexdigest()
        text, decode_error = _decode_utf8(raw)
        if decode_error is not None or text is None:
            episode.status = "error"
            episode.error = {"category": "invalid_artifact", "message": decode_error or "decode error"}
            return episode
        if warmup:
            if time.monotonic() >= deadline:
                episode.status = "error"
                episode.error = {"category": "timeout", "message": f"warmup exceeded {timeout}s"}
                return episode
            if not saw_visible_text or not text.strip():
                episode.status = "error"
                episode.error = {"category": "empty_response", "message": "warmup produced no visible content"}
                return episode
            episode.artifact = text
            episode.artifact_sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
            return episode
        try:
            artifact = text if text_case is not None else parse_artifact(text, max_bytes)
        except ArtifactError as exc:
            episode.status = "error"
            episode.error = {"category": exc.category, "message": exc.message}
            return episode
        episode.artifact = artifact
        episode.artifact_sha256 = hashlib.sha256(artifact.encode("utf-8")).hexdigest()
        return episode
