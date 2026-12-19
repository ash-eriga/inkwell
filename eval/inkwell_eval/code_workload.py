"""Isolated Python code-generation workload for the decode family.

Each seeded case asks for a small self-contained utility that parses
deployment route records.  The prompt carries only the specification and a
short example.  Hidden functional inputs and expected results remain in this
trusted process and are never mounted into the candidate sandbox.

Candidate source runs under the pinned ``/usr/bin/bwrap`` binary with all
namespaces unshared, an empty environment, a read-only ``/usr`` mount, only
the sandbox directory mounted read-only, no host ``/proc``, and process
CPU/memory/file/output/time limits.  Just JSON inputs cross stdin and stdout;
the parent compares returned values against the seeded expectations.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import resource
import shutil
import signal
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FUNCTION_NAME = "parse_routes"
PROBE_NAMES = ("prompt_echo", "truncated_reference", "repetition", "stub", "buggy")

MAX_SOURCE_BYTES = 64 * 1024
MAX_OUTPUT_BYTES = 256 * 1024
MAX_FILE_BYTES = 512 * 1024
CPU_SECONDS = 3
WALL_TIMEOUT_S = 5.0
MEMORY_BYTES = 512 * 1024 * 1024
MAX_OPEN_FILES = 64

_BWRAP = Path("/usr/bin/bwrap")
_PYTHON = "/usr/bin/python3"
_PROTOCOL = "inkwell-code-v1"

_ROOT_NAMES = (
    "api", "auth", "billing", "catalog", "checkout", "edge", "events",
    "feed", "health", "media", "orders", "search", "static", "users", "webhooks",
)
_CHILD_NAMES = (
    "v1", "v2", "v3", "create", "list", "sync", "status", "batch", "export",
    "replay", "search", "items", "sessions", "tokens", "events",
)
_BACKENDS = (
    "web", "app", "edge", "api", "db", "cache", "gateway", "worker", "node",
)
_BACKEND_SUFFIXES = ("01", "02", "03", "07", "12", "edge-a", "local", "svc.local", "v2")

_BRIDGE_SOURCE = '''import contextlib
import importlib.util
import json
import resource
import sys

_PROTOCOL = "inkwell-code-v1"
_VALUE_ERROR = ValueError
_DUMPS = json.dumps


class _Sink:
    def write(self, value):
        return len(value)

    def flush(self):
        pass


def _write_result(stream, document):
    stream.write(_DUMPS(document, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    stream.flush()


def main():
    resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))
    payload = json.loads(sys.stdin.read())
    function_name = payload["function"]
    cases = payload["cases"]
    stream = sys.stdout
    document = {"protocol": _PROTOCOL, "results": []}
    try:
        with contextlib.redirect_stdout(_Sink()), contextlib.redirect_stderr(_Sink()):
            spec = importlib.util.spec_from_file_location("candidate", sys.argv[1])
            module = importlib.util.module_from_spec(spec)
            sys.modules["candidate"] = module
            spec.loader.exec_module(module)
    except BaseException:
        document["load_error"] = True
        _write_result(stream, document)
        return
    function = getattr(module, function_name, None)
    if not callable(function):
        document["load_error"] = True
        _write_result(stream, document)
        return
    for case in cases:
        identifier = case["id"]
        try:
            with contextlib.redirect_stdout(_Sink()), contextlib.redirect_stderr(_Sink()):
                value = function(case["input"])
            try:
                _DUMPS(value, ensure_ascii=False, allow_nan=False)
            except Exception:
                document["results"].append(
                    {"id": identifier, "ok": False, "is_value_error": False}
                )
                continue
            document["results"].append({"id": identifier, "ok": True, "value": value})
        except BaseException as exc:
            document["results"].append({
                "id": identifier,
                "ok": False,
                "is_value_error": isinstance(exc, _VALUE_ERROR),
            })
    _write_result(stream, document)


main()
'''


@dataclass(frozen=True)
class CodeCase:
    """One generated code-generation workload case."""

    prompt: str
    reference: str
    probes: dict[str, str] = field(default_factory=dict, repr=False, compare=False)
    _spec: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    def evaluate(self, answer: Any) -> dict[str, Any]:
        """Grade candidate source against the hidden specification."""
        return _evaluate(self._spec, answer)


def make_case(seed: int) -> CodeCase:
    """Return a deterministic code case for ``seed``."""
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError("seed must be an integer")
    material = f"inkwell-code-workload-v1:{seed}".encode("utf-8")
    rng = random.Random(int.from_bytes(hashlib.sha256(material).digest()[:16], "big"))
    spec = _build_spec(rng)
    reference = _render_reference(spec)
    prompt = _render_prompt(spec)
    probes = _build_probes(spec, reference, prompt)
    return CodeCase(prompt=prompt, reference=reference, probes=probes, _spec=spec)


def _check(name: str, passed: bool, detail: str) -> dict[str, Any]:
    return {"name": name, "detail": detail, "passed": bool(passed)}


def _result(checks: list[dict[str, Any]]) -> dict[str, Any]:
    failed = [dict(check) for check in checks if not check["passed"]]
    return {
        "passed": not failed,
        "checks": [dict(check) for check in checks],
        "failed_checks": failed,
    }


# ---------------------------------------------------------------------------
# Seeded specification and hidden functional cases
# ---------------------------------------------------------------------------


def _separator_class(separators: tuple[str, ...]) -> str:
    return "[" + "".join(re.escape(separator) for separator in separators) + "]"


def _separator_phrase(separators: tuple[str, ...]) -> str:
    if "|" in separators:
        return "any comma, semicolon, or '|'"
    return "any comma or semicolon"


def _build_spec(rng: random.Random) -> dict[str, Any]:
    separators = (",", ";") if rng.random() < 0.5 else (",", ";", "|")
    max_priority = rng.choice((50, 100, 250))
    spec: dict[str, Any] = {
        "function": FUNCTION_NAME,
        "separators": separators,
        "max_priority": max_priority,
    }
    spec["example_lines"] = _build_example_lines(rng, spec)
    spec["cases"] = _build_hidden_cases(rng, spec)
    return spec


def _random_backend(rng: random.Random) -> str:
    return f"{rng.choice(_BACKENDS)}-{rng.choice(_BACKEND_SUFFIXES)}"


def _clean_routes(rng: random.Random, spec: dict[str, Any], count: int,
                  priorities: list[int] | None = None) -> list[dict[str, Any]]:
    routes: list[dict[str, Any]] = []
    used: set[str] = set()
    while len(routes) < count:
        path = f"/{rng.choice(_ROOT_NAMES)}/{rng.choice(_CHILD_NAMES)}-{rng.randint(10, 99)}"
        if path in used:
            continue
        used.add(path)
        priority = priorities[len(routes)] if priorities else rng.randint(0, spec["max_priority"])
        routes.append({
            "path": path,
            "backend": _random_backend(rng),
            "priority": priority,
        })
    return routes


def _record_text(route: dict[str, Any], separator: str, *,
                 raw_path: str | None = None,
                 raw_backend: str | None = None,
                 raw_priority: str | None = None,
                 comment: str | None = None,
                 padded: bool = False) -> str:
    fields = [
        route["path"] if raw_path is None else raw_path,
        route["backend"] if raw_backend is None else raw_backend,
        str(route["priority"]) if raw_priority is None else raw_priority,
    ]
    if padded:
        line = f"  {fields[0]} {separator} {fields[1]} {separator} {fields[2]}  "
    else:
        line = separator.join(fields)
    if comment is not None:
        line = f"{line} #{comment}"
    return line


def _build_example_lines(rng: random.Random, spec: dict[str, Any]) -> list[str]:
    first, second = _clean_routes(
        rng, spec, 2,
        [max(1, spec["max_priority"] // 5), max(2, spec["max_priority"] // 2)],
    )
    first_line = _record_text(
        first, ",", raw_backend=first["backend"].upper(),
        comment=rng.choice(("edge ingress", "public route", "canary")),
    )
    second_line = _record_text(
        second, ";",
        raw_path=f"//{second['path'].strip('/')}/",
        raw_backend=second["backend"].upper(),
    )
    return [first_line, second_line]


def _oracle_parse(spec: dict[str, Any], text: str) -> list[dict[str, Any]]:
    separator_re = re.compile(_separator_class(spec["separators"]))
    max_priority = spec["max_priority"]
    routes: dict[str, dict[str, Any]] = {}
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        fields = [part.strip() for part in separator_re.split(line)]
        if len(fields) != 3 or any(not field for field in fields):
            raise ValueError("bad record")
        path_text, backend_text, priority_text = fields
        if any(character.isspace() for character in path_text):
            raise ValueError("bad path")
        path = "/" + re.sub(r"/+", "/", path_text).strip("/")
        backend = backend_text.lower()
        if re.fullmatch(r"[a-z0-9][a-z0-9.-]*", backend) is None:
            raise ValueError("bad backend")
        if re.fullmatch(r"[0-9]+", priority_text) is None:
            raise ValueError("bad priority")
        priority = int(priority_text)
        if not 0 <= priority <= max_priority:
            raise ValueError("priority out of range")
        if path in routes:
            raise ValueError("duplicate path")
        routes[path] = {"path": path, "backend": backend, "priority": priority}
    return sorted(routes.values(), key=lambda route: (-route["priority"], route["path"]))


def _build_hidden_cases(rng: random.Random, spec: dict[str, Any]) -> list[dict[str, Any]]:
    separators = spec["separators"]
    max_priority = spec["max_priority"]
    cases: list[dict[str, Any]] = []

    def add(name: str, text: str, expect_ok: bool) -> None:
        try:
            value = _oracle_parse(spec, text)
        except ValueError:
            ok, value = False, None
        else:
            ok = True
        if ok != expect_ok:
            raise RuntimeError(f"hidden case generator mismatch: {name}")
        cases.append({
            "name": name,
            "input": text,
            "expected_ok": ok,
            "expected": value,
        })

    add("empty_input", "", True)
    add("comments_only", "\n# deployment routes\n   # generated config\n\t\n# end\n", True)

    basic = _clean_routes(
        rng, spec, 4,
        [max_priority // 5, max_priority, max_priority // 2, (max_priority * 3) // 5],
    )
    basic_lines = [
        _record_text(route, rng.choice(separators), padded=index % 2 == 0)
        for index, route in enumerate(basic)
    ]
    add("basic_records", "\n".join(basic_lines) + "\n", True)

    commented = _clean_routes(
        rng, spec, 3,
        [max_priority // 4, (max_priority * 2) // 3, 1],
    )
    commented_lines = [
        f"# {rng.choice(('ingress', 'internal', 'public'))} record",
        _record_text(commented[0], rng.choice(separators), padded=True,
                     comment="edge ingress"),
        "",
        _record_text(commented[1], rng.choice(separators),
                     comment=rng.choice(("canary", "managed"))),
        "   # trailing comment",
        _record_text(commented[2], rng.choice(separators), padded=True),
    ]
    add("comments_and_whitespace", "\n".join(commented_lines) + "\n", True)

    mixed = _clean_routes(rng, spec, 1, [max(1, max_priority // 3)])[0]
    add(
        "mixed_separators",
        f"  {mixed['path']} ; {mixed['backend']} , {mixed['priority']}#mixed note",
        True,
    )

    normalized = _clean_routes(
        rng, spec, 3,
        [max_priority - 1, max_priority // 2, 0],
    )
    root_name = rng.choice(_ROOT_NAMES)
    upper_path = f"//{root_name}//{rng.choice(_CHILD_NAMES).upper()}/"
    no_leading = f"{rng.choice(_ROOT_NAMES)}/{rng.choice(_CHILD_NAMES)}/"
    normalization_lines = [
        _record_text(normalized[0], rng.choice(separators),
                     raw_path=upper_path,
                     raw_backend=f" {normalized[0]['backend'].upper()} "),
        _record_text(normalized[1], rng.choice(separators), padded=True,
                     raw_path=no_leading,
                     raw_backend=normalized[1]["backend"].upper()),
        _record_text(normalized[2], rng.choice(separators),
                     raw_path="///",
                     raw_backend=normalized[2]["backend"]),
    ]
    add("normalization", "\n".join(normalization_lines), True)

    tied = _clean_routes(
        rng, spec, 5,
        [0, max_priority, max_priority // 2, max_priority // 2, 1],
    )
    tied_lines = [
        _record_text(route, rng.choice(separators), padded=index == 3)
        for index, route in enumerate(tied)
    ]
    add("priority_order_and_ties", "\n".join(tied_lines), True)

    boundary = _clean_routes(rng, spec, 2, [max_priority, 0])
    add(
        "boundary_priorities",
        "\n".join(_record_text(route, rng.choice(separators)) for route in boundary),
        True,
    )

    if "|" in separators:
        pipe_routes = _clean_routes(
            rng, spec, 2, [max_priority // 3 + 1, max_priority // 2 + 1]
        )
        add(
            "pipe_separator",
            "\n".join(_record_text(route, "|", padded=True) for route in pipe_routes),
            True,
        )
    else:
        pipe_route = _clean_routes(rng, spec, 1)[0]
        add(
            "pipe_separator",
            _record_text(pipe_route, "|"), False,
        )

    duplicate = _clean_routes(rng, spec, 1)[0]
    duplicate_path = duplicate["path"]
    duplicate_raw = "//" + duplicate_path.strip("/").replace("/", "//") + "/"
    duplicate_backend = _random_backend(rng)
    add(
        "duplicate_normalized_path",
        "\n".join([
            _record_text(duplicate, rng.choice(separators)),
            _record_text(duplicate, rng.choice(separators),
                         raw_path=duplicate_raw, raw_backend=duplicate_backend),
        ]),
        False,
    )

    base = _clean_routes(rng, spec, 1, [max_priority // 2])[0]
    separator = rng.choice(separators)
    add("missing_field",
        separator.join([base["path"], base["backend"]]), False)
    add("extra_field",
        separator.join([base["path"], base["backend"], str(base["priority"]), "extra"]),
        False)
    add("empty_field",
        f"{base['path']}{separator}   {separator}{base['priority']}", False)
    add("trailing_separator",
        separator.join([base["path"], base["backend"], str(base["priority"]), ""]),
        False)

    add("priority_text", f"{base['path']}{separator}{base['backend']}{separator}high", False)
    add("priority_non_ascii_digit",
        f"{base['path']}{separator}{base['backend']}{separator}\u0661", False)
    add("priority_decimal",
        f"{base['path']}{separator}{base['backend']}{separator}1.5", False)
    add("priority_signed",
        f"{base['path']}{separator}{base['backend']}{separator}+5", False)
    add("priority_negative",
        f"{base['path']}{separator}{base['backend']}{separator}-1", False)
    add("priority_out_of_range",
        f"{base['path']}{separator}{base['backend']}{separator}{max_priority + 1}", False)
    add("bad_backend_character",
        f"{base['path']}{separator}bad_host{separator}{base['priority']}", False)
    add("bad_backend_start",
        f"{base['path']}{separator}.bad{separator}{base['priority']}", False)
    add("bad_path_whitespace",
        f"{base['path'][:-1]} x{separator}{base['backend']}{separator}{base['priority']}",
        False)
    add("wrong_separator",
        f"{base['path']}:{base['backend']}:{base['priority']}", False)

    valid_route = _clean_routes(rng, spec, 1, [3])[0]
    add(
        "valid_then_invalid",
        _record_text(valid_route, rng.choice(separators))
        + "\n\n"
        + separator.join([valid_route["path"] + "-next", valid_route["backend"]]),
        False,
    )

    return cases


# ---------------------------------------------------------------------------
# Prompt, reference and probes
# ---------------------------------------------------------------------------


def _render_prompt(spec: dict[str, Any]) -> str:
    separators = spec["separators"]
    max_priority = spec["max_priority"]
    example = "\n".join(spec["example_lines"])
    return (
        "Write one self-contained Python module (stdlib only). Define:\n\n"
        f"    {FUNCTION_NAME}(text: str) -> list[dict]\n\n"
        "Parse deployment routes, one per line. Strip '#' comments and surrounding whitespace; "
        "skip blank lines. Split fields on "
        f"{_separator_phrase(separators)}. Split on each delimiter, then strip each field. "
        "Keep empty fields while validating: extra delimiters (even at the end) and missing "
        "fields are errors. Require exactly three non-empty fields: path, backend, priority.\n\n"
        "Normalize:\n"
        "- path: reject empty or whitespace-containing values. Prepend '/' if missing, "
        "collapse slash runs, and remove trailing '/' except for root. Preserve case. "
        "Both 'Api/v2' and '//Api//v2/' become '/Api/v2'; '///' becomes '/'.\n"
        "- backend: lowercase; must start with an ASCII letter or digit and contain only ASCII "
        "letters, digits, '.' or '-'.\n"
        f"- priority: match [0-9]+ before converting to an int from 0 to {max_priority} "
        "inclusive. Unicode digits, signs, and decimals are errors.\n\n"
        "Raise ValueError on a malformed record, invalid field, out-of-range priority, or "
        "duplicate normalized path.\n\n"
        "Return {\"path\": ..., \"backend\": ..., \"priority\": ...} dicts sorted by priority "
        "descending, then path ascending; [] if empty. Return only Python source (bare or one "
        "```python fence), with no prose or trailing text.\n\n"
        "Example input:\n"
        f"{example}\n"
    )


_REFERENCE_TEMPLATE = '''import re

MAX_PRIORITY = @@MAX_PRIORITY@@
SEPARATORS = re.compile(r"@@SEPARATORS@@")
BACKEND = re.compile(r"[a-z0-9][a-z0-9.-]*")
PRIORITY = re.compile(r"[0-9]+")


def parse_routes(text):
    routes = {}
    for number, raw_line in enumerate(text.splitlines(), 1):
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        fields = [field.strip() for field in SEPARATORS.split(line)]
        if len(fields) != 3 or any(not field for field in fields):
            raise ValueError(f"line {number}: expected path, backend, priority")
        path_text, backend_text, priority_text = fields
        if any(character.isspace() for character in path_text):
            raise ValueError(f"line {number}: invalid path")
        path = "/" + re.sub(r"/+", "/", path_text).strip("/")
        backend = backend_text.lower()
        if BACKEND.fullmatch(backend) is None:
            raise ValueError(f"line {number}: invalid backend")
        if PRIORITY.fullmatch(priority_text) is None:
            raise ValueError(f"line {number}: invalid priority")
        priority = int(priority_text)
        if priority > MAX_PRIORITY:
            raise ValueError(f"line {number}: priority out of range")
        if path in routes:
            raise ValueError(f"line {number}: duplicate path")
        routes[path] = {"path": path, "backend": backend, "priority": priority}
    return sorted(routes.values(), key=lambda route: (-route["priority"], route["path"]))
'''


def _render_reference(spec: dict[str, Any]) -> str:
    return (
        _REFERENCE_TEMPLATE
        .replace("@@MAX_PRIORITY@@", str(spec["max_priority"]))
        .replace("@@SEPARATORS@@", _separator_class(spec["separators"]))
    )


def _build_probes(spec: dict[str, Any], reference: str, prompt: str) -> dict[str, str]:
    function_name = spec["function"]
    truncated = reference[: max(1, len(reference) // 2)]
    repetition = "x = 0\n" * 200
    stub = f"def {function_name}(text):\n    return []\n"
    buggy = '''import re


def @@FUNCTION@@(text):
    routes = []
    for line in text.splitlines():
        record = line.split("#", 1)[0].strip()
        if not record:
            continue
        parts = [part.strip() for part in re.split(r"[,;]", record)]
        if len(parts) != 3:
            raise ValueError("bad record")
        path, backend, priority = parts
        backend = backend.lower()
        if re.fullmatch(r"[a-z0-9][a-z0-9.-]*", backend) is None:
            raise ValueError("bad backend")
        try:
            value = int(priority)
        except ValueError:
            raise ValueError("bad priority")
        routes.append({
            "path": "/" + path.strip("/"),
            "backend": backend,
            "priority": value,
        })
    return sorted(routes, key=lambda route: (route["priority"], route["path"]))
'''.replace("@@FUNCTION@@", function_name)
    return {
        "prompt_echo": prompt,
        "truncated_reference": truncated,
        "repetition": repetition,
        "stub": stub,
        "buggy": buggy,
    }


# ---------------------------------------------------------------------------
# Answer parsing and parent-side comparison
# ---------------------------------------------------------------------------


def _extract_source(answer: Any) -> tuple[str | None, str]:
    if not isinstance(answer, str):
        return None, "answer is not text"
    if not answer.strip():
        return None, "empty answer"
    text = answer.replace("\r\n", "\n").replace("\r", "\n")
    stripped = text.strip()
    lines = stripped.split("\n")
    if lines[0].strip().startswith("```"):
        opening = lines[0].strip()
        info = opening[3:].strip().lower()
        if info not in ("", "python", "py", "python3"):
            return None, "fence is not Python"
        if len(lines) < 2 or lines[-1].strip() != "```":
            return None, "expected exactly one fenced code block"
        body = lines[1:-1]
        if any(line.strip() == "```" for line in body):
            return None, "expected exactly one fenced code block"
        source = "\n".join(body) + "\n"
        if not source.strip():
            return None, "empty answer"
        return source, ""
    return stripped + "\n", ""


def _json_equal(actual: Any, expected: Any) -> bool:
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        if set(actual) != set(expected):
            return False
        return all(_json_equal(actual[key], expected[key]) for key in expected)
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _json_equal(left, right) for left, right in zip(actual, expected)
        )
    return actual == expected


def _evaluate(spec: dict[str, Any], answer: Any) -> dict[str, Any]:
    source, reason = _extract_source(answer)
    if source is None:
        return _result([_check("format", False, reason)])
    try:
        size = len(source.encode("utf-8"))
    except UnicodeEncodeError:
        return _result([_check("format", False, "source is not valid UTF-8")])
    if size > MAX_SOURCE_BYTES:
        return _result([_check("format", False, "source exceeds size limit")])
    try:
        compile(source, "<candidate>", "exec")
    except Exception:
        return _result([_check("syntax", False, "source does not compile")])
    cases = spec.get("cases", [])
    payload = {
        "protocol": _PROTOCOL,
        "function": spec.get("function", FUNCTION_NAME),
        "cases": [{"id": case["name"], "input": case["input"]} for case in cases],
    }
    try:
        payload_bytes = json.dumps(
            payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode("utf-8")
    except Exception:
        return _result([_check("harness", False, "could not encode hidden inputs")])
    executed = _run_sandbox(source, payload_bytes)
    if not executed["ok"]:
        return _result([_check("execute", False, executed["detail"])])
    document = executed["document"]
    if document.get("load_error"):
        return _result([_check("load", False, "module could not be loaded or lacks parse_routes")])
    results = document.get("results")
    if not isinstance(results, list) or len(results) != len(cases):
        return _result([_check("protocol", False, "invalid sandbox response")])
    by_id: dict[str, dict[str, Any]] = {}
    for item in results:
        if (not isinstance(item, dict)
                or not isinstance(item.get("id"), str)
                or not isinstance(item.get("ok"), bool)
                or item["id"] in by_id):
            return _result([_check("protocol", False, "invalid sandbox response")])
        by_id[item["id"]] = item
    if set(by_id) != {case["name"] for case in cases}:
        return _result([_check("protocol", False, "invalid sandbox response")])
    checks: list[dict[str, Any]] = []
    for case in cases:
        item = by_id[case["name"]]
        if case["expected_ok"]:
            if not item["ok"]:
                checks.append(_check(case["name"], False, "unexpected exception"))
            else:
                try:
                    equal = _json_equal(item.get("value"), case["expected"])
                except RecursionError:
                    equal = False
                if not equal:
                    checks.append(_check(case["name"], False, "wrong return value"))
                else:
                    checks.append(_check(case["name"], True, "ok"))
        else:
            if item["ok"]:
                checks.append(_check(
                    case["name"], False, "returned a value instead of raising ValueError"
                ))
            elif item.get("is_value_error") is not True:
                checks.append(_check(case["name"], False, "raised a non-ValueError exception"))
            else:
                checks.append(_check(case["name"], True, "ok"))
    return _result(checks)


# ---------------------------------------------------------------------------
# Pinned bubblewrap sandbox execution
# ---------------------------------------------------------------------------


def _reject_constant(value: str) -> Any:
    raise ValueError(f"invalid JSON constant: {value}")


def _limit_child() -> None:
    os.setsid()
    limits = (
        (resource.RLIMIT_CPU, (CPU_SECONDS, CPU_SECONDS + 1)),
        (resource.RLIMIT_AS, (MEMORY_BYTES, MEMORY_BYTES)),
        (resource.RLIMIT_FSIZE, (MAX_FILE_BYTES, MAX_FILE_BYTES)),
        (resource.RLIMIT_CORE, (0, 0)),
        (resource.RLIMIT_NOFILE, (MAX_OPEN_FILES, MAX_OPEN_FILES)),
    )
    for limit, values in limits:
        resource.setrlimit(limit, values)


def _kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def _read_limited(path: Path, limit: int) -> bytes | None:
    with open(path, "rb") as handle:
        data = handle.read(limit + 1)
    if len(data) > limit:
        return None
    return data


def _sandbox_command(sandbox_dir: Path) -> list[str]:
    argv = [
        str(_BWRAP), "--unshare-all", "--die-with-parent", "--new-session",
        "--cap-drop", "ALL", "--clearenv",
        "--ro-bind", "/usr", "/usr",
    ]
    for path in ("/bin", "/lib", "/lib64", "/sbin"):
        if Path(path).exists() or Path(path).is_symlink():
            argv += ["--ro-bind", path, path]
    if Path("/etc/ld.so.cache").exists():
        argv += ["--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache"]
    argv += [
        "--ro-bind", str(sandbox_dir), "/sandbox",
        "--dev", "/dev",
        "--chdir", "/sandbox",
        "--", _PYTHON, "-I", "-S", "-B",
        "/sandbox/bridge.py", "/sandbox/candidate.py",
    ]
    return argv


def _run_sandbox(source: str, payload: bytes) -> dict[str, Any]:
    if not _BWRAP.is_file() or not Path(_PYTHON).is_file():
        return {"ok": False, "detail": "sandbox unavailable"}
    sandbox_dir: Path | None = None
    try:
        sandbox_dir = Path(tempfile.mkdtemp(prefix="inkwell-code-sandbox-"))
        (sandbox_dir / "bridge.py").write_text(_BRIDGE_SOURCE, encoding="utf-8")
        (sandbox_dir / "candidate.py").write_text(source, encoding="utf-8")
        argv = _sandbox_command(sandbox_dir)
        with tempfile.TemporaryDirectory(prefix="inkwell-code-io-") as io_dir:
            out_path = Path(io_dir) / "stdout"
            err_path = Path(io_dir) / "stderr"
            with open(out_path, "wb") as out_file, open(err_path, "wb") as err_file:
                try:
                    proc = subprocess.Popen(
                        argv,
                        stdin=subprocess.PIPE,
                        stdout=out_file,
                        stderr=err_file,
                        env={},
                        close_fds=True,
                        preexec_fn=_limit_child,
                    )
                except (OSError, subprocess.SubprocessError):
                    return {"ok": False, "detail": "sandbox could not start"}
                timed_out = False
                try:
                    proc.communicate(input=payload, timeout=WALL_TIMEOUT_S)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    _kill_group(proc)
                    try:
                        proc.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                except (OSError, ValueError):
                    _kill_group(proc)
                    proc.wait()
                    return {"ok": False, "detail": "sandbox communication failed"}
                finally:
                    if proc.poll() is None:
                        _kill_group(proc)
                        proc.kill()
                        proc.wait()
            if timed_out:
                return {"ok": False, "detail": "timeout"}
            raw = _read_limited(out_path, MAX_OUTPUT_BYTES)
            if raw is None:
                return {"ok": False, "detail": "output limit exceeded"}
            if proc.returncode != 0:
                return {"ok": False, "detail": "candidate exited unsuccessfully"}
            try:
                text = raw.decode("utf-8")
                document = json.loads(text, parse_constant=_reject_constant)
            except (UnicodeDecodeError, ValueError, TypeError, RecursionError, MemoryError):
                return {"ok": False, "detail": "invalid JSON output"}
            if not isinstance(document, dict) or document.get("protocol") != _PROTOCOL:
                return {"ok": False, "detail": "invalid JSON output"}
            return {"ok": True, "document": document}
    except OSError:
        return {"ok": False, "detail": "sandbox unavailable"}
    finally:
        if sandbox_dir is not None:
            shutil.rmtree(sandbox_dir, ignore_errors=True)
