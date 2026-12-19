"""Python interface to the isolated browser oracle."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from . import EVALUATOR_VERSION, KIND_QUALIFICATION, SCHEMA_VERSION
from .tasks import Task

DRIVER_PATH = Path(__file__).resolve().parent / "browser_driver.js"
DRIVER_TIMEOUT_S = 240


class OracleError(RuntimeError):
    """The browser oracle could not produce a trustworthy result."""


def driver_sha256() -> str:
    return hashlib.sha256(DRIVER_PATH.read_bytes()).hexdigest()


def _node_binary() -> str:
    configured = os.environ.get("INKWELL_EVAL_NODE")
    if configured:
        return configured
    found = shutil.which("node")
    if not found:
        raise OracleError("node executable not found; the browser oracle needs Node.js + Playwright")
    return found


def evaluate(task: Task, candidates: list[dict[str, str]], timeout_s: float = DRIVER_TIMEOUT_S) -> list[dict[str, Any]]:
    """Evaluate candidate HTML strings for one task and return driver results."""
    if not candidates:
        return []
    job = {
        "task": {
            "id": task.id,
            "family": task.family,
            "broken_html": task.broken_html,
            "reference_html": task.reference_html,
            "spec": task.spec,
        },
        "candidates": candidates,
    }
    node = _node_binary()
    try:
        proc = subprocess.run(
            [node, str(DRIVER_PATH)],
            input=json.dumps(job),
            text=True,
            capture_output=True,
            cwd=str(DRIVER_PATH.parent),
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired as exc:
        raise OracleError(f"browser oracle timed out after {timeout_s}s for {task.id}") from exc
    if proc.returncode != 0:
        stderr = (proc.stderr or "").strip()
        raise OracleError(f"browser oracle failed for {task.id}: {stderr[-2000:]}")
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise OracleError(f"browser oracle returned invalid JSON for {task.id}: {exc}") from exc
    if not payload.get("ok"):
        raise OracleError(f"browser oracle reported failure for {task.id}: {payload}")
    results = payload.get("results")
    if (not isinstance(results, list)
            or any(not isinstance(row, dict) for row in results)
            or [row.get("label") for row in results] != [candidate["label"] for candidate in candidates]):
        raise OracleError(f"browser oracle result inventory mismatch for {task.id}")
    return results


def build_qualification(task: Task, reference: dict[str, Any], null_page: dict[str, Any],
                        null_empty: dict[str, Any], *, driver_hash: str | None = None) -> dict[str, Any]:
    reference_ok = bool(reference.get("passed")) and not reference.get("failed_checks")
    reference_has_checks = bool(reference.get("checks"))
    null_page_rejected = (not bool(null_page.get("passed"))) and bool(null_page.get("failed_checks"))
    null_empty_rejected = (not bool(null_empty.get("passed"))) and bool(null_empty.get("error"))
    qualified = reference_ok and reference_has_checks and null_page_rejected and null_empty_rejected
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": KIND_QUALIFICATION,
        "evaluator_version": EVALUATOR_VERSION,
        "task_id": task.id,
        "family": task.family,
        "qualified": qualified,
        "viewports": [v["name"] for v in task.spec.get("viewports", [])],
        "oracle_driver_sha256": driver_hash or driver_sha256(),
        "reference": {
            "passed": bool(reference.get("passed")),
            "check_count": len(reference.get("checks", [])),
            "failed_check_count": len(reference.get("failed_checks", [])),
            "failed_checks": [
                {"viewport": c.get("viewport"), "name": c.get("name"), "detail": c.get("detail")}
                for c in reference.get("failed_checks", [])[:20]
            ],
        },
        "null_page": {
            "passed": bool(null_page.get("passed")),
            "failed_check_count": len(null_page.get("failed_checks", [])),
            "sample_failed_checks": [
                {"viewport": c.get("viewport"), "name": c.get("name"), "detail": c.get("detail")}
                for c in null_page.get("failed_checks", [])[:10]
            ],
        },
        "null_empty": {
            "passed": bool(null_empty.get("passed")),
            "error": null_empty.get("error"),
        },
        "checks": [
            {
                "label": "reference",
                "passed": bool(reference.get("passed")),
                "failed": [
                    {"viewport": c.get("viewport"), "name": c.get("name")}
                    for c in reference.get("failed_checks", [])
                ],
            },
            {
                "label": "null_page",
                "passed": bool(null_page.get("passed")),
                "failed": [
                    {"viewport": c.get("viewport"), "name": c.get("name")}
                    for c in null_page.get("failed_checks", [])[:20]
                ],
            },
            {
                "label": "null_empty",
                "passed": bool(null_empty.get("passed")),
                "error": null_empty.get("error"),
            },
        ],
    }


def qualify_and_evaluate(task: Task, artifacts: list[dict[str, str]]) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Qualify the task and score artifacts using its trusted oracle."""
    if task.text_case is None:
        return _qualify_and_evaluate(task, artifacts)
    case = task.text_case
    probes = {
        "prompt_echo": case.prompt,
        "truncated_reference": case.reference[:len(case.reference) // 2],
        "repetition": "unavailable " * 100,
    }
    driver = "text_workloads.py"
    if task.family == "decode":
        probes = case.probes
        driver = "code_workload.py"
    probe_results = {name: case.evaluate(answer) for name, answer in probes.items()}
    null_page = probe_results["prompt_echo"]
    empty = case.evaluate("")
    if not empty["passed"]:
        empty = {**empty, "error": "empty response"}
    grader_hash = hashlib.sha256(Path(__file__).with_name(driver).read_bytes()).hexdigest()
    qualification = build_qualification(
        task, case.evaluate(case.reference), null_page, empty, driver_hash=grader_hash,
    )
    qualification["text_probes"] = {
        name: not result["passed"] and bool(result["failed_checks"])
        for name, result in probe_results.items()
    }
    qualification["qualified"] &= all(qualification["text_probes"].values())
    return qualification, {row["label"]: case.evaluate(row["html"]) for row in artifacts}


def _qualify_and_evaluate(task: Task, artifacts: list[dict[str, str]]) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    candidates = [
        {"label": "__reference__", "html": task.reference_html},
        {"label": "__null_page__", "html": task.broken_html},
        {"label": "__null_empty__", "html": ""},
        *artifacts,
    ]
    results = evaluate(task, candidates)
    by_label = {result.get("label"): result for result in results}
    qualification = build_qualification(
        task,
        by_label["__reference__"],
        by_label["__null_page__"],
        by_label["__null_empty__"],
    )
    expected_checks = [(c["viewport"], c["name"]) for c in by_label["__reference__"]["checks"]]
    for result in results[3:]:
        if result.get("passed"):
            actual_checks = [(c["viewport"], c["name"]) for c in result["checks"]]
            if actual_checks != expected_checks:
                raise OracleError(f"browser oracle check inventory mismatch for {task.id}: {result['label']}")
    artifact_results = {
        result.get("label"): result
        for result in results
        if result.get("label") not in ("__reference__", "__null_page__", "__null_empty__")
    }
    return qualification, artifact_results


def qualify_task(task: Task) -> dict[str, Any]:
    """Qualify a single task: reference must pass and both null responses must fail."""
    if task.text_case is not None:
        return qualify_and_evaluate(task, [])[0]
    results = evaluate(task, [
        {"label": "__reference__", "html": task.reference_html},
        {"label": "__null_page__", "html": task.broken_html},
        {"label": "__null_empty__", "html": ""},
    ])
    by_label = {result.get("label"): result for result in results}
    return build_qualification(
        task,
        by_label["__reference__"],
        by_label["__null_page__"],
        by_label["__null_empty__"],
    )
