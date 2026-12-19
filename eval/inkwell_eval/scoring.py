"""Paired scoring, verdicts, and versioned receipt validation."""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

from . import (
    ALL_FAMILIES, CANONICAL_STARTUP_CAP_S, CANONICAL_SUITE_FAMILIES, EVALUATOR_VERSION,
    KIND_DIAGNOSTIC, KIND_OFFICIAL, SCHEMA_VERSION, SUITE_FAMILIES, WARMUP_TIMEOUT_S,
    get_suite_name,
)


class ReceiptValidationError(ValueError):
    pass


def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * q
    low = int(math.floor(rank))
    high = int(math.ceil(rank))
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def _distribution(values: list[float]) -> dict[str, Any]:
    return {
        "n": len(values),
        "min_ms": round(min(values), 3) if values else None,
        "p50_ms": round(percentile(values, 0.50), 3) if values and percentile(values, 0.5) is not None else None,
        "p95_ms": round(percentile(values, 0.95), 3) if len(values) >= 5 and percentile(values, 0.95) is not None else None,
        "max_ms": round(max(values), 3) if values else None,
    }


def aggregate_metrics(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(episodes)
    resolved = 0
    latencies: list[float] = []
    ttft_visible: list[float] = []
    ttft_reasoning: list[float] = []
    errors: dict[str, int] = {}
    finish_reasons: dict[str, int] = {}
    for ep in episodes:
        elapsed = ep.get("elapsed_ms")
        if _finite_number(elapsed):
            latencies.append(float(elapsed))
        if ep.get("resolved") is True:
            resolved += 1
        err = ep.get("error")
        if isinstance(err, dict) and err.get("category"):
            cat = str(err["category"])
            errors[cat] = errors.get(cat, 0) + 1
        fr = ep.get("finish_reason")
        if fr:
            finish_reasons[str(fr)] = finish_reasons.get(str(fr), 0) + 1
        tv = ep.get("ttft_visible_ms")
        if _finite_number(tv):
            ttft_visible.append(float(tv))
        tr = ep.get("ttft_reasoning_ms")
        if _finite_number(tr):
            ttft_reasoning.append(float(tr))
    sum_latency = sum(latencies) if latencies else 0.0
    cost_per_solved = (sum_latency / resolved) if resolved > 0 else None
    return {
        "total_tasks": total,
        "resolved": resolved,
        "resolution_rate": (resolved / total) if total else 0.0,
        "sum_latency_ms": round(sum_latency, 3),
        "cost_per_solved_ms": None if cost_per_solved is None else round(cost_per_solved, 3),
        "cost_undefined_reason": None if cost_per_solved is not None else "zero resolutions",
        "elapsed_ms_distribution": _distribution(latencies),
        "ttft_visible_ms_distribution": _distribution(ttft_visible),
        "ttft_reasoning_ms_distribution": _distribution(ttft_reasoning),
        "errors_by_category": dict(sorted(errors.items())),
        "finish_reasons": dict(sorted(finish_reasons.items())),
    }


def _paired_contract_issues(baseline: list[dict[str, Any]], candidate: list[dict[str, Any]],
                            task_public: list[dict[str, Any]]) -> list[str]:
    issues: list[str] = []
    task_ids = [t["id"] for t in task_public]
    b_by = {ep.get("task_id"): ep for ep in baseline}
    c_by = {ep.get("task_id"): ep for ep in candidate}
    if set(b_by) != set(task_ids) or set(c_by) != set(task_ids):
        issues.append("episode task ids do not match the generated suite")
        return issues
    if len(b_by) != len(baseline) or len(c_by) != len(candidate):
        issues.append("duplicate task episodes")
        return issues
    families = list(dict.fromkeys(
        task.get("family") for task in task_public if task.get("family") is not None
    ))
    if families:
        try:
            get_suite_name(families)
        except ValueError as exc:
            issues.append(f"suite task families cannot be pooled across types: {exc}")
    for task in task_public:
        tid = task["id"]
        b, c = b_by[tid], c_by[tid]
        if b.get("seed") != c.get("seed"):
            issues.append(f"seed mismatch for {tid}")
        if task.get("request_seed") is not None:
            if b.get("seed") != task["request_seed"] or c.get("seed") != task["request_seed"]:
                issues.append(f"request seed differs from manifest pairing for {tid}")
        baseline_report, candidate_report = b.get("request_provenance"), c.get("request_provenance")
        if isinstance(baseline_report, dict) and isinstance(candidate_report, dict):
            if _effective_profile(baseline_report) != _effective_profile(candidate_report):
                issues.append(f"effective runtime profile differs between variants for {tid}")
    return issues


def _effective_profile(report: dict[str, Any]) -> tuple[Any, ...]:
    backend = report.get("backend")
    backend = backend if isinstance(backend, dict) else {}
    runtime = backend.get("runtime")
    runtime = runtime if isinstance(runtime, dict) else {}
    return (backend.get("model_kind"), *(runtime.get(field) for field in (
        "kv_mode", "host_ram_mode", "graphs_enabled", "mtp_drafts", "experts_total",
    )))


def _paired_metrics(baseline_eps: list[dict[str, Any]], candidate_eps: list[dict[str, Any]]) -> dict[str, Any]:
    b = aggregate_metrics(baseline_eps)
    c = aggregate_metrics(candidate_eps)
    b_res, c_res = b["resolved"], c["resolved"]
    quality_regression_tasks: list[str] = []
    b_by = {ep.get("task_id"): ep for ep in baseline_eps}
    c_by = {ep.get("task_id"): ep for ep in candidate_eps}
    for tid, bep in b_by.items():
        cep = c_by.get(tid)
        if bep.get("resolved") is True and (cep is None or cep.get("resolved") is not True):
            quality_regression_tasks.append(tid)
    quality_delta_tasks = c_res - b_res
    if b["cost_per_solved_ms"] is not None and c["cost_per_solved_ms"] is not None and b["cost_per_solved_ms"] > 0:
        cost_delta_pct = (c["cost_per_solved_ms"] / b["cost_per_solved_ms"] - 1.0) * 100.0
        speedup_ratio = b["cost_per_solved_ms"] / c["cost_per_solved_ms"] if c["cost_per_solved_ms"] > 0 else None
    else:
        cost_delta_pct = None
        speedup_ratio = None
    return {
        "baseline": b,
        "candidate": c,
        "resolved_delta_tasks": quality_delta_tasks,
        "quality_regression_tasks": sorted(quality_regression_tasks),
        "cost_per_solved_delta_pct": None if cost_delta_pct is None else round(cost_delta_pct, 4),
        "speedup_ratio": None if speedup_ratio is None else round(speedup_ratio, 4),
    }


def _canonical_text_family(task_public: list[dict[str, Any]]) -> str | None:
    families = {
        task.get("family") for task in task_public
        if isinstance(task, dict) and task.get("family") is not None
    }
    if len(families) == 1:
        family = next(iter(families))
        if family in ("decode", "prefill"):
            return family
    return None


def _episode_workload_timing_ms(row: dict[str, Any], family: str) -> float | None:
    elapsed = row.get("elapsed_ms")
    ttft = row.get("ttft_visible_ms")
    stats = row.get("stream_stats")
    last_visible = stats.get("last_visible_ms") if isinstance(stats, dict) else None
    if not all(_finite_number(value) for value in (ttft, last_visible, elapsed)):
        return None
    ttft_ms, last_ms, elapsed_ms = float(ttft), float(last_visible), float(elapsed)
    if not (0.0 < ttft_ms <= last_ms <= elapsed_ms):
        return None
    if family == "decode":
        return last_ms - ttft_ms if last_ms > ttft_ms else None
    return ttft_ms


def _paired_workload_timing(
    baseline_eps: list[dict[str, Any]], candidate_eps: list[dict[str, Any]],
    task_public: list[dict[str, Any]], family: str,
) -> tuple[dict[str, Any] | None, float | None]:
    b_by = {ep.get("task_id"): ep for ep in baseline_eps}
    c_by = {ep.get("task_id"): ep for ep in candidate_eps}
    task_ids: list[str] = []
    baseline_values: list[float] = []
    candidate_values: list[float] = []
    for task in task_public:
        tid = task.get("id")
        bep, cep = b_by.get(tid), c_by.get(tid)
        if bep is None or cep is None:
            continue
        if bep.get("resolved") is not True or cep.get("resolved") is not True:
            continue
        baseline_ms = _episode_workload_timing_ms(bep, family)
        candidate_ms = _episode_workload_timing_ms(cep, family)
        if baseline_ms is None or candidate_ms is None:
            raise ValueError(
                f"canonical {family} workload timing evidence is missing or invalid for {tid}"
            )
        task_ids.append(str(tid))
        baseline_values.append(baseline_ms)
        candidate_values.append(candidate_ms)
    if not baseline_values:
        return None, None
    baseline_median = float(percentile(baseline_values, 0.5))
    candidate_median = float(percentile(candidate_values, 0.5))
    delta = (candidate_median / baseline_median - 1.0) * 100.0
    block = {
        "family": family,
        "metric": "visible_decode_ms" if family == "decode" else "ttft_visible_ms",
        "jointly_resolved_tasks": len(task_ids),
        "baseline_median_ms": round(baseline_median, 3),
        "candidate_median_ms": round(candidate_median, 3),
        "paired_delta_pct": round(delta, 4),
        "tasks": task_ids,
    }
    return block, delta


def compare_cell(*, baseline_eps: list[dict[str, Any]], candidate_eps: list[dict[str, Any]],
                 task_public: list[dict[str, Any]], quality_margin_tasks: int,
                 speedup_threshold_pct: float, pairing_issues: list[str] | None = None) -> dict[str, Any]:
    metrics = _paired_metrics(baseline_eps, candidate_eps)
    reasons: list[str] = []
    issues = list(pairing_issues) if pairing_issues else []
    issues.extend(_paired_contract_issues(baseline_eps, candidate_eps, task_public))
    if issues:
        return {
            "verdict": "REJECT (CONTRACT_MISMATCH)",
            "reasons": sorted(set(issues)),
            "contract_match": False,
            "metrics": metrics,
        }
    b_res = metrics["baseline"]["resolved"]
    c_res = metrics["candidate"]["resolved"]
    if b_res == 0:
        reasons.append(f"baseline resolved zero tasks; cost per solved task is undefined")
        return {
            "verdict": "REJECT (NO_BASELINE_SOLUTIONS)",
            "reasons": reasons,
            "contract_match": True,
            "metrics": metrics,
        }
    if c_res == 0:
        reasons.append("candidate resolved zero tasks; cost per solved task is undefined")
        return {
            "verdict": "REJECT (NO_SOLUTIONS)",
            "reasons": reasons,
            "contract_match": True,
            "metrics": metrics,
        }
    workload_family = _canonical_text_family(task_public)
    workload_block: dict[str, Any] | None = None
    workload_delta: float | None = None
    if workload_family is not None:
        try:
            workload_block, workload_delta = _paired_workload_timing(
                baseline_eps, candidate_eps, task_public, workload_family
            )
        except ValueError as exc:
            reasons.append(str(exc))
            return {
                "verdict": "REJECT (NO_METRIC)",
                "reasons": reasons,
                "contract_match": True,
                "metrics": metrics,
            }
        if workload_block is not None:
            metrics["workload_timing"] = workload_block
    if b_res - c_res > quality_margin_tasks or len(metrics["quality_regression_tasks"]) > quality_margin_tasks:
        reasons.append(
            f"candidate resolved {c_res}/{len(candidate_eps)} vs baseline {b_res}/{len(baseline_eps)}; "
            f"{len(metrics['quality_regression_tasks'])} formerly solved tasks regressed; "
            f"quality margin is {quality_margin_tasks}"
        )
        return {
            "verdict": "REJECT (QUALITY_DROP)",
            "reasons": reasons,
            "contract_match": True,
            "metrics": metrics,
        }
    b_cost = metrics["baseline"]["cost_per_solved_ms"]
    c_cost = metrics["candidate"]["cost_per_solved_ms"]
    delta = metrics["cost_per_solved_delta_pct"]
    if b_cost is None or c_cost is None or delta is None:
        reasons.append("cost per solved task could not be computed")
        return {
            "verdict": "REJECT (NO_METRIC)",
            "reasons": reasons,
            "contract_match": True,
            "metrics": metrics,
        }
    by_id = {ep["task_id"]: ep for ep in baseline_eps}
    failure_credit = sum(
        max(0.0, float(by_id[ep["task_id"]]["elapsed_ms"]) - float(ep["elapsed_ms"]))
        for ep in candidate_eps
        if ep.get("resolved") is not True
        and _finite_number(ep.get("elapsed_ms"))
        and _finite_number(by_id[ep["task_id"]].get("elapsed_ms"))
    )
    delta += 100.0 * failure_credit / c_res / b_cost
    metrics["decision_cost_delta_pct"] = round(delta, 4)
    threshold = float(speedup_threshold_pct)
    eps = 1e-9
    if workload_family is not None:
        if workload_block is None or workload_delta is None:
            reasons.append(
                f"canonical {workload_family} workload timing delta is undefined for jointly resolved rows"
            )
            return {
                "verdict": "REJECT (NO_METRIC)",
                "reasons": reasons,
                "contract_match": True,
                "metrics": metrics,
            }
        decision_delta = max(delta, workload_delta)
        metrics["decision_workload_delta_pct"] = round(workload_delta, 4)
        metrics["decision_delta_pct"] = round(decision_delta, 4)
        scope = (
            f"cost per solved task changed {delta:+.3f}% (E2E guard) and "
            f"{workload_family} workload timing changed {workload_delta:+.3f}% across "
            f"{workload_block['jointly_resolved_tasks']} jointly resolved task(s); "
            f"decision delta is max {decision_delta:+.3f}%"
        )
        if decision_delta > threshold + eps:
            verdict = "REJECT (REGRESSION)"
            reasons.append(f"{scope} above threshold {threshold:.3f}%")
        elif decision_delta < -threshold - eps:
            verdict = "ACCEPT (SPEEDUP)"
            reasons.append(
                f"{scope} below -{threshold:.3f}% with quality preserved"
            )
        else:
            verdict = "ACCEPT (NEUTRAL)"
            reasons.append(f"{scope} within noise threshold {threshold:.3f}%")
    elif delta > threshold + eps:
        verdict = "REJECT (REGRESSION)"
        reasons.append(
            f"cost per solved task increased by {delta:+.3f}% (threshold {threshold:.3f}%)"
        )
    elif delta < -threshold - eps:
        verdict = "ACCEPT (SPEEDUP)"
        reasons.append(
            f"cost per solved task decreased by {delta:+.3f}% (threshold {threshold:.3f}%) "
            f"with quality preserved"
        )
    else:
        verdict = "ACCEPT (NEUTRAL)"
        reasons.append(
            f"cost per solved task changed {delta:+.3f}% within noise threshold {threshold:.3f}%"
        )
    return {
        "verdict": verdict,
        "reasons": reasons,
        "contract_match": True,
        "metrics": metrics,
    }


def overall_verdict(cell_comparisons: dict[str, dict[str, Any]]) -> dict[str, Any]:
    verdicts = {name: comp["verdict"] for name, comp in cell_comparisons.items()}
    reasons: list[str] = []
    for name, comp in cell_comparisons.items():
        for reason in comp.get("reasons", []):
            reasons.append(f"{name}: {reason}")
    if not verdicts:
        return {"verdict": "REJECT (NO_CELLS)", "reasons": ["no cells were evaluated"], "cell_verdicts": verdicts}
    if any(v.startswith("REJECT") for v in verdicts.values()):
        rejected = sorted(name for name, v in verdicts.items() if v.startswith("REJECT"))
        return {
            "verdict": "REJECT (MULTI_CELL_FAILURE)" if len(rejected) > 1 else
                       cell_comparisons[rejected[0]]["verdict"],
            "reasons": reasons,
            "cell_verdicts": verdicts,
        }
    if all(v == "ACCEPT (SPEEDUP)" for v in verdicts.values()):
        verdict = "ACCEPT (SPEEDUP)"
    else:
        verdict = "ACCEPT (NEUTRAL)"
    return {"verdict": verdict, "reasons": reasons, "cell_verdicts": verdicts}


def write_receipt_atomic(path: Path, data: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".inkwell-eval-receipt-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
        os.replace(temp_name, path)
    finally:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass


def _walk_non_finite(value: Any, path: str = "$") -> list[str]:
    issues: list[str] = []
    if isinstance(value, float) and not math.isfinite(value):
        issues.append(f"{path}: non-finite number")
    elif isinstance(value, dict):
        for key, item in value.items():
            issues.extend(_walk_non_finite(item, f"{path}.{key}"))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            issues.extend(_walk_non_finite(item, f"{path}[{index}]"))
    return issues


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_sha256_hex(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _valid_error_block(error: Any) -> bool:
    return (
        isinstance(error, dict)
        and isinstance(error.get("category"), str)
        and bool(error["category"])
        and (error.get("message") is None or isinstance(error.get("message"), str))
    )


def canonical_preparation_issues(episodes: list[dict[str, Any]]) -> list[str]:
    """Return pairing issues for canonical episodes whose serve preparation failed."""
    issues: list[str] = []
    for ep in episodes:
        if not isinstance(ep, dict):
            continue
        error = ep.get("error")
        category = error.get("category") if isinstance(error, dict) else None
        if not isinstance(category, str):
            continue
        if not (category in ("serve_preparation", "serve_warmup")
                or category.startswith("serve_start")):
            continue
        issue = f"{ep.get('task_id')} failed serve preparation"
        if issue not in issues:
            issues.append(issue)
    return issues


def _expected_serve_rounds(
    expected_tasks: list[dict[str, Any]], policy: Any,
) -> list[list[dict[str, Any]]]:
    per_round = policy.get("serve_tasks_per_round") if isinstance(policy, dict) else None
    if per_round:
        round_size = min(int(per_round), len(expected_tasks))
    elif len(expected_tasks) == 1:
        round_size = 1
    else:
        round_size = max(1, (len(expected_tasks) + 1) // 2)
    return [
        expected_tasks[index:index + round_size]
        for index in range(0, len(expected_tasks), round_size)
    ]


def _canonical_warmup_errors(
    where: str, session: dict[str, Any], *, has_measured: bool,
) -> list[str]:
    errors: list[str] = []
    if "warmup" not in session:
        errors.append(f"{where}.warmup is missing from the canonical session record")
        return errors
    warmup = session.get("warmup")
    startup = session.get("startup_ms")
    if warmup is None:
        if startup is not None:
            errors.append(f"{where}.warmup must not be null after successful server startup")
        if has_measured:
            errors.append(
                f"{where}.warmup evidence is missing for resolved or measured episodes"
            )
        return errors
    if not isinstance(warmup, dict):
        errors.append(f"{where}.warmup must be null or an object")
        return errors
    if startup is None:
        errors.append(f"{where}.warmup must be null when server startup failed")
    required = {"elapsed_ms", "status", "timeout_s", "error"}
    if set(warmup) != required:
        errors.append(
            f"{where}.warmup must contain exactly elapsed_ms, status, timeout_s, and error"
        )
    elapsed = warmup.get("elapsed_ms")
    timeout_s = warmup.get("timeout_s")
    status = warmup.get("status")
    error = warmup.get("error")
    if not _finite_number(elapsed) or float(elapsed) <= 0:
        errors.append(f"{where}.warmup.elapsed_ms must be finite and positive")
    if (not _finite_number(timeout_s) or not 0 < float(timeout_s) <= WARMUP_TIMEOUT_S):
        errors.append(
            f"{where}.warmup.timeout_s must be in (0, {WARMUP_TIMEOUT_S}]"
        )
    elif status == "ok" and _finite_number(elapsed) and float(elapsed) > float(timeout_s) * 1000.0:
        errors.append(f"{where}.warmup.elapsed_ms exceeds its declared timeout")
    if status not in ("ok", "error"):
        errors.append(f"{where}.warmup.status must be ok or error")
    session_error = session.get("error")
    if status == "ok":
        if error is not None:
            errors.append(f"{where}.warmup.error must be null when status is ok")
        if session_error is not None:
            errors.append(f"{where}.error must be null when warmup succeeded")
    else:
        if not _valid_error_block(error):
            errors.append(f"{where}.warmup.error must describe the warmup failure")
        if not _valid_error_block(session_error):
            errors.append(f"{where}.error must describe the warmup failure")
        elif (_valid_error_block(error)
              and session_error.get("category") != error.get("category")):
            errors.append(f"{where}.error must match the warmup failure category")
        if has_measured:
            errors.append(
                f"{where}.warmup must have status ok for resolved or measured episodes"
            )
    return errors


def _canonical_session_errors(
    cell_name: str, cell: dict[str, Any], rows_by_variant: dict[str, list[Any]],
    expected_tasks: list[dict[str, Any]], *, policy: Any, surface: Any,
) -> list[str]:
    errors: list[str] = []
    sessions = cell.get("sessions")
    if not isinstance(sessions, dict):
        return [f"cells.{cell_name}.sessions missing"]
    if set(sessions) != {"baseline", "candidate"}:
        errors.append(
            f"cells.{cell_name}.sessions must contain exactly baseline and candidate lists"
        )
    rounds = _expected_serve_rounds(expected_tasks, policy)
    episode_by_id = {
        variant: {
            row.get("task_id"): row
            for row in rows_by_variant.get(variant, [])
            if isinstance(row, dict)
        }
        for variant in ("baseline", "candidate")
    }
    startup_timeout_s = float(
        policy.get("server_startup_timeout_s", 240.0)
        if isinstance(policy, dict) else 240.0
    )
    startup_cap_ms = min(startup_timeout_s, CANONICAL_STARTUP_CAP_S) * 1000.0
    for variant in ("baseline", "candidate"):
        rows = sessions.get(variant)
        if not isinstance(rows, list):
            errors.append(f"cells.{cell_name}.sessions.{variant} must be a list")
            continue
        if len(rows) != len(rounds):
            errors.append(
                f"cells.{cell_name}.sessions.{variant} round inventory mismatch: "
                f"expected {len(rounds)} session(s), got {len(rows)}"
            )
        for round_index, round_tasks in enumerate(rounds):
            if round_index >= len(rows):
                break
            session = rows[round_index]
            where = f"cells.{cell_name}.sessions.{variant}[{round_index}]"
            if not isinstance(session, dict):
                errors.append(f"{where} must be an object")
                continue
            expected_session_id = f"{cell_name}-round{round_index}-{variant}"
            expected_task_ids = [task["id"] for task in round_tasks]
            if session.get("session_id") != expected_session_id:
                errors.append(
                    f"{where}.session_id must be {expected_session_id!r}"
                )
            if session.get("variant") != variant:
                errors.append(f"{where}.variant must be {variant!r}")
            if session.get("surface") != surface:
                errors.append(f"{where}.surface must be {surface!r}")
            if not _is_int(session.get("round")) or session.get("round") != round_index:
                errors.append(f"{where}.round must be {round_index}")
            if session.get("task_ids") != expected_task_ids:
                errors.append(
                    f"{where}.task_ids must be the round task inventory {expected_task_ids!r}"
                )
            if "startup_ms" not in session:
                errors.append(f"{where}.startup_ms is missing")
            startup = session.get("startup_ms")
            if startup is None:
                if not _valid_error_block(session.get("error")):
                    errors.append(
                        f"{where}.startup_ms is null without a server startup error"
                    )
            elif not _finite_number(startup) or float(startup) <= 0:
                errors.append(f"{where}.startup_ms must be finite and positive")
            elif float(startup) > startup_cap_ms:
                errors.append(
                    f"{where}.startup_ms exceeds the capped manifest startup timeout "
                    f"{startup_cap_ms} ms"
                )
            session_error = session.get("error")
            if session_error is not None and not _valid_error_block(session_error):
                errors.append(f"{where}.error must be null or an error object")
            measured = []
            warmup = session.get("warmup")
            prepared = startup is not None and isinstance(warmup, dict) and warmup.get("status") == "ok"
            for task in round_tasks:
                ep = episode_by_id[variant].get(task["id"])
                if ep is None:
                    continue
                if ep.get("session_id") != expected_session_id:
                    errors.append(
                        f"{where} does not match episode {task['id']} session_id "
                        f"{ep.get('session_id')!r}"
                    )
                if bool(canonical_preparation_issues([ep])) == prepared:
                    errors.append(f"{where} preparation outcome contradicts episode {task['id']}")
                if (ep.get("resolved") is True
                        or ep.get("status") == "ok"
                        or _finite_number(ep.get("elapsed_ms"))):
                    measured.append(task["id"])
            has_measured = bool(measured)
            if startup is None and has_measured:
                errors.append(
                    f"{where}.startup_ms is missing for resolved or measured episodes"
                )
            errors.extend(
                _canonical_warmup_errors(where, session, has_measured=has_measured)
            )
    return errors


def _expected_tasks_for_suite(suite: Any, seed_base: Any) -> list[dict[str, Any]]:
    from .protocol import seed_for_index
    from .tasks import generate_tasks

    if not isinstance(suite, dict):
        raise ValueError("suite block missing")
    suite_seed = suite.get("suite_seed")
    task_count = suite.get("task_count")
    families = suite.get("families")
    if not _is_int(suite_seed):
        raise ValueError("suite.suite_seed must be an integer")
    if not _is_int(task_count) or not (1 <= task_count <= 64):
        raise ValueError("suite.task_count must be an integer in 1..64")
    if (not isinstance(families, list) or not families
            or any(not isinstance(family, str) for family in families)
            or len(set(families)) != len(families)):
        raise ValueError("suite.families must be a non-empty unique string list")
    if any(family not in ALL_FAMILIES for family in families):
        raise ValueError(f"suite.families must be a subset of {list(ALL_FAMILIES)}")
    suite_name = suite.get("name")
    if suite_name not in SUITE_FAMILIES:
        raise ValueError(f"unsupported suite name {suite_name!r}")
    if suite_name in CANONICAL_SUITE_FAMILIES:
        expected_families = list(CANONICAL_SUITE_FAMILIES[suite_name])
        if families != expected_families:
            raise ValueError(
                f"canonical suite {suite_name!r} requires exactly one family "
                f"{expected_families[0]!r}"
            )
    try:
        derived_suite = get_suite_name(families)
    except ValueError as exc:
        raise ValueError(str(exc)) from exc
    if derived_suite != suite_name:
        raise ValueError(
            f"suite.families {families!r} identify suite {derived_suite!r}, not {suite_name!r}"
        )
    if not _is_int(seed_base) or seed_base < 0:
        raise ValueError("sampling.seed_base must be an integer >= 0")
    tasks = generate_tasks(suite_seed, task_count, families)
    result: list[dict[str, Any]] = []
    for task in tasks:
        public = task.public_dict()
        public["generation_seed"] = public.pop("seed")
        public["request_seed"] = seed_for_index(seed_base, task.index)
        public["seed"] = public["request_seed"]
        result.append(public)
    return result


def _expected_tasks_from_manifest(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    suite = manifest.get("suite")
    sampling = manifest.get("sampling")
    if not isinstance(suite, dict) or not isinstance(sampling, dict):
        raise ValueError("manifest suite/sampling missing")
    return _expected_tasks_for_suite(suite, sampling.get("seed_base"))


def _task_row_errors(errors: list[str], stored: list[Any], expected: list[dict[str, Any]]) -> None:
    if len(stored) != len(expected):
        errors.append(
            f"suite.tasks row count {len(stored)} does not match generated task_count {len(expected)} "
            "(omitted or extra task row)"
        )
    if stored == expected:
        return
    expected_ids = [row["id"] for row in expected]
    stored_ids = [row.get("id") if isinstance(row, dict) else None for row in stored]
    known_stored_ids = {value for value in stored_ids if isinstance(value, str)}
    if known_stored_ids != set(expected_ids):
        missing = sorted(set(expected_ids) - known_stored_ids)
        extra = sorted(known_stored_ids - set(expected_ids))
        if missing:
            errors.append(f"suite.tasks is missing generated task rows: {missing}")
        if extra:
            errors.append(f"suite.tasks contains unknown task rows: {extra}")
        if not missing and not extra:
            errors.append("suite.tasks contains duplicate or malformed task rows")
    elif stored_ids != expected_ids:
        errors.append("suite.tasks rows are swapped or reordered relative to the generated suite")
    for index, expected_row in enumerate(expected):
        if index >= len(stored):
            break
        row = stored[index]
        if not isinstance(row, dict):
            errors.append(f"suite.tasks[{index}] must be an object")
            continue
        if row.get("id") != expected_row["id"]:
            continue
        if (row.get("seed") != expected_row["seed"]
                or row.get("request_seed") != expected_row["request_seed"]):
            errors.append(
                f"suite.tasks[{index}] seed mismatch for {expected_row['id']}: "
                f"stored seed={row.get('seed')!r} request_seed={row.get('request_seed')!r}, "
                f"expected request_seed={expected_row['request_seed']!r}"
            )
        if row.get("generation_seed") != expected_row["generation_seed"]:
            errors.append(
                f"suite.tasks[{index}] generation_seed mismatch for {expected_row['id']}"
            )
        diff_keys = sorted(
            key for key in set(row) | set(expected_row)
            if row.get(key) != expected_row.get(key)
        )
        if any(key not in ("seed", "request_seed", "generation_seed") for key in diff_keys):
            errors.append(
                f"suite.tasks[{index}] does not match generated task metadata for "
                f"{expected_row['id']}: {diff_keys}"
            )


def _canonical_qualification_errors(prefix: str, index: int, row: dict[str, Any],
                                    family: str) -> list[str]:
    errors: list[str] = []
    where = f"{prefix}.tasks[{index}]"
    if row.get("family") != family:
        errors.append(f"{where}.family {row.get('family')!r} does not match task family {family!r}")
    if not _is_sha256_hex(row.get("oracle_driver_sha256")):
        errors.append(f"{where}.oracle_driver_sha256 must be a sha256 hex digest")
    if family == "pi_html":
        viewports = row.get("viewports")
        if (not isinstance(viewports, list) or not viewports
                or any(not isinstance(viewport, str) or not viewport for viewport in viewports)
                or len(set(viewports)) != len(viewports)):
            errors.append(f"{where}.viewports must list unique browser viewports")
    elif family in ("decode", "prefill"):
        probes = row.get("text_probes")
        required_probes = {"prompt_echo", "truncated_reference", "repetition"}
        if family == "decode":
            required_probes |= {"stub", "buggy"}
        if (not isinstance(probes, dict)
                or not required_probes <= set(probes)
                or any(probes.get(name) is not True for name in required_probes)):
            errors.append(
                f"{where}.text_probes must reject {sorted(required_probes)}"
            )
    reference = row.get("reference")
    check_count = reference.get("check_count") if isinstance(reference, dict) else None
    if (not isinstance(reference, dict) or reference.get("passed") is not True
            or not _is_int(check_count) or check_count <= 0
            or reference.get("failed_check_count") != 0):
        errors.append(f"{where}.reference qualification evidence is missing or failed")
    null_page = row.get("null_page")
    if (not isinstance(null_page, dict) or null_page.get("passed") is not False
            or not _is_int(null_page.get("failed_check_count"))
            or null_page.get("failed_check_count") <= 0):
        errors.append(f"{where}.null_page qualification evidence is missing or not rejected")
    null_empty = row.get("null_empty")
    if (not isinstance(null_empty, dict) or null_empty.get("passed") is not False
            or not null_empty.get("error")):
        errors.append(f"{where}.null_empty qualification evidence is missing or not rejected")
    return errors


def _qualification_row_errors(
    errors: list[str], prefix: str, qualification: Any, expected_tasks: list[dict[str, Any]] | None,
    *, suite_name: str | None = None,
) -> None:
    if not isinstance(qualification, dict):
        errors.append(f"{prefix} missing")
        return
    if qualification.get("all_qualified") is not True:
        errors.append(f"{prefix}.all_qualified must be true")
    if expected_tasks is None:
        return
    qualification_tasks = qualification.get("tasks")
    if not isinstance(qualification_tasks, list) or len(qualification_tasks) != len(expected_tasks):
        errors.append(f"{prefix}.tasks rows do not match the generated task suite")
        return
    expected_ids = [row["id"] for row in expected_tasks]
    qualification_ids = [
        row.get("task_id") if isinstance(row, dict) else None
        for row in qualification_tasks
    ]
    if qualification_ids != expected_ids:
        errors.append(f"{prefix}.tasks rows are swapped, reordered, or mismatched")
    canonical = suite_name in CANONICAL_SUITE_FAMILIES
    for index, row in enumerate(qualification_tasks):
        if not isinstance(row, dict):
            continue
        if row.get("qualified") is not True:
            errors.append(f"{prefix}.tasks[{index}] is not qualified")
        if canonical and index < len(expected_tasks):
            expected_family = expected_tasks[index].get("family")
            if expected_family:
                errors.extend(_canonical_qualification_errors(prefix, index, row, expected_family))


def _matches_float(actual: Any, expected: float) -> bool:
    return type(actual) in (int, float) and expected - 1e-6 < actual < expected + 1e-6


def _pi_usage_totals(usage: Any, max_tokens: int) -> dict[str, int] | None:
    if not isinstance(usage, dict):
        return None
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    total = usage.get("total_tokens")
    if not all(_is_int(value) and value >= 0 for value in (prompt, completion, total)):
        return None
    if total != prompt + completion or completion > max_tokens:
        return None
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
    }


def _strict_pi_request_errors(request: Any, *, expected_seed: Any, max_tokens: int) -> list[str]:
    if not isinstance(request, dict):
        return ["request evidence is missing"]
    required = {
        "model", "cap_field", "cap_value", "seed", "reasoning_effort",
        "sampling_overrides", "stream", "include_usage", "messages_count",
        "roles", "tool_names", "request_bytes", "assistant_tool_calls", "tool_call_associations",
    }
    if set(request) != required:
        return ["request evidence does not match validate_chat_request output"]
    errors: list[str] = []
    if not isinstance(request.get("model"), str) or not request["model"]:
        errors.append("request model must be a non-empty string")
    if request.get("cap_field") not in ("max_completion_tokens", "max_tokens"):
        errors.append("request cap_field must be max_completion_tokens or max_tokens")
    if not _is_int(request.get("cap_value")) or request["cap_value"] != max_tokens:
        errors.append("request cap_value must match the manifest max_tokens")
    if not _is_int(request.get("seed")) or request["seed"] != expected_seed:
        errors.append("request seed must match the task request seed")
    if request.get("reasoning_effort") is not None:
        errors.append("request reasoning_effort must be absent or null")
    if request.get("sampling_overrides") != []:
        errors.append("request sampling_overrides must be empty")
    if request.get("stream") is not True or request.get("include_usage") is not True:
        errors.append("request must enable stream and include_usage")
    messages_count = request.get("messages_count")
    roles = request.get("roles")
    if (not _is_int(messages_count) or messages_count < 1
            or not isinstance(roles, list)
            or len(roles) != messages_count
            or any(not isinstance(role, str) or not role for role in roles)):
        errors.append("request must carry non-empty message roles")
    if request.get("tool_names") != ["read", "edit"]:
        errors.append("request tool_names must be read and edit")
    request_bytes = request.get("request_bytes")
    if not _is_int(request_bytes) or request_bytes <= 0:
        errors.append("request_bytes must be a positive integer")
    return errors


def _strict_pi_response_errors(
    response: Any, *, expected_finish_reason: str | None, max_tokens: int,
) -> tuple[list[str], dict[str, int] | None]:
    if not isinstance(response, dict):
        return ["response evidence is missing"], None
    required = {
        "status", "content_type", "wire_bytes", "content_bytes", "reasoning_bytes",
        "sse_events", "done_sentinel", "finish_reason", "usage", "terminal_ok", "tool_calls",
        "elapsed_ms", "ttft_visible_ms", "last_visible_ms",
    }
    errors: list[str] = []
    if not required <= set(response) or not set(response) <= required | {"client_error"}:
        errors.append("response evidence does not match the native relay record")
    if response.get("status") != 200 or not _is_int(response.get("status")):
        errors.append("response status must be 200")
    content_type = response.get("content_type")
    if not isinstance(content_type, str) or "text/event-stream" not in content_type.lower():
        errors.append("response content_type must be text/event-stream")
    if not _is_int(response.get("wire_bytes")) or response["wire_bytes"] <= 0:
        errors.append("response wire_bytes must be positive")
    for key in ("content_bytes", "reasoning_bytes"):
        if not _is_int(response.get(key)) or response[key] < 0:
            errors.append(f"response {key} must be a non-negative integer")
    elapsed = response.get("elapsed_ms")
    if not _finite_number(elapsed) or float(elapsed) <= 0:
        errors.append("response elapsed_ms must be finite and positive")
    ttft_visible = response.get("ttft_visible_ms")
    last_visible = response.get("last_visible_ms")
    for key, value in (("ttft_visible_ms", ttft_visible), ("last_visible_ms", last_visible)):
        if value is not None and (not _finite_number(value) or float(value) <= 0):
            errors.append(f"response {key} must be null or a finite positive number")
    if (ttft_visible is None) != (last_visible is None):
        errors.append(
            "response ttft_visible_ms and last_visible_ms must be both present or both null"
        )
    content_bytes = response.get("content_bytes")
    is_final = expected_finish_reason == "stop"
    if is_final and content_bytes == 0:
        errors.append("Pi final response must contain visible text")
    if is_final and (ttft_visible is None or last_visible is None):
        errors.append("Pi final response requires ttft_visible_ms and last_visible_ms")
    elif (_finite_number(ttft_visible) and _finite_number(last_visible)
          and _finite_number(elapsed)
          and not (0.0 < float(ttft_visible) <= float(last_visible) <= float(elapsed))):
        errors.append(
            "response timing must satisfy 0 < ttft_visible_ms <= "
            "last_visible_ms <= elapsed_ms"
        )
    if not _is_int(response.get("sse_events")) or response["sse_events"] <= 0:
        errors.append("response sse_events must be positive")
    if response.get("done_sentinel") is not True:
        errors.append("response done_sentinel must be true")
    if response.get("terminal_ok") is not True:
        errors.append("response terminal_ok must be true")
    if "client_error" in response and not isinstance(response["client_error"], str):
        errors.append("response client_error must be a string")
    if expected_finish_reason is not None and response.get("finish_reason") != expected_finish_reason:
        errors.append(f"response finish_reason must be {expected_finish_reason}")
    usage = response.get("usage")
    totals = _pi_usage_totals(usage, max_tokens)
    if totals is None:
        errors.append("response usage must contain valid token counts within max_tokens")
    return errors, totals


def _strict_pi_candidate_stats_errors(
    stats: Any, usage_totals: dict[str, int] | None, *, max_tokens: int,
    turn_index: int, previous_prompt_tokens: int | None,
) -> list[str]:
    required = {
        "schema", "finish_reason", "prompt_tokens", "prefilled_tokens",
        "completion_tokens", "prefill_ms", "decode_ms", "trusted",
    }
    if (not isinstance(stats, dict)
            or not required <= set(stats)
            or not set(stats) <= required | {"cached_prompt_tokens"}):
        return ["per-turn candidate_reported_stats is missing native oracle stats"]
    errors: list[str] = []
    if stats.get("trusted") is not False:
        errors.append("per-turn candidate_reported_stats must be untrusted")
    if stats.get("schema") != 1 or stats.get("finish_reason") != "stop":
        errors.append("per-turn candidate_reported_stats must record schema 1 and natural stop")
    prompt = stats.get("prompt_tokens")
    completion = stats.get("completion_tokens")
    prefilled = stats.get("prefilled_tokens")
    cached = stats.get("cached_prompt_tokens", 0)
    prompt_ok = _is_int(prompt) and prompt > 0
    if not prompt_ok or not _is_int(completion) or completion <= 0:
        errors.append("per-turn candidate_reported_stats token counts must be positive")
    elif completion > max_tokens:
        errors.append("per-turn candidate_reported_stats completion exceeds max_tokens")
    if not _is_int(prefilled) or prefilled < 0:
        errors.append(
            "per-turn candidate_reported_stats prefilled_tokens must be a non-negative integer"
        )
    if not _is_int(cached) or cached < 0:
        errors.append(
            "per-turn candidate_reported_stats cached_prompt_tokens must be a non-negative integer"
        )
    if (prompt_ok and _is_int(prefilled) and prefilled >= 0
            and _is_int(cached) and cached >= 0):
        if prefilled + cached != prompt:
            errors.append(
                "per-turn candidate_reported_stats must satisfy "
                "prefilled_tokens + cached_prompt_tokens == prompt_tokens"
            )
        if turn_index == 0:
            if cached != 0:
                errors.append(
                    "per-turn candidate_reported_stats turn 1 must report zero cached prompt tokens"
                )
        elif (not _is_int(previous_prompt_tokens) or previous_prompt_tokens <= 0
              or cached > previous_prompt_tokens):
            errors.append(
                "per-turn candidate_reported_stats cached prompt tokens cannot exceed "
                "the previous turn prompt"
            )
    for key in ("prefill_ms", "decode_ms"):
        value = stats.get(key)
        if not _finite_number(value) or value < 0:
            errors.append(f"per-turn candidate_reported_stats {key} must be finite and non-negative")
    if usage_totals is not None and prompt_ok and _is_int(completion):
        expected_usage = {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
        }
        if usage_totals != expected_usage:
            errors.append("response usage must match per-turn candidate_reported_stats")
    return errors


def _strict_pi_provenance_errors(
    report: Any, *, expected_seed: Any, sampling_spec: Any,
    expected_cell: dict[str, Any], checkpoint_path: str | None,
) -> list[str]:
    if not isinstance(report, dict):
        return ["per-turn request_provenance is missing"]
    errors: list[str] = []
    if (report.get("schema") != 1 or report.get("surface") != "serve_chat"
            or report.get("strict_eval") is not True or report.get("trusted") is not False):
        errors.append("per-turn request_provenance is not a strict untrusted serve_chat report")
    effort_value = expected_cell.get("effort")
    effort_map = {
        "none": 0.0, "off": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7,
        "high": 0.9, "xhigh": 0.99, "max": 0.99,
    }
    if isinstance(effort_value, str) and effort_value in effort_map:
        expected_effort = effort_map[effort_value]
    else:
        try:
            expected_effort = float(effort_value)
        except (TypeError, ValueError):
            expected_effort = None
    if expected_effort is None or not _matches_float(report.get("effort"), expected_effort):
        errors.append("per-turn request_provenance effort does not match the manifest cell")
    expected_model = (
        f"/inkwell-model/{Path(checkpoint_path).name}"
        if isinstance(checkpoint_path, str) and checkpoint_path else None
    )
    backend = report.get("backend")
    if not isinstance(backend, dict):
        errors.append("per-turn request_provenance backend is missing")
    else:
        config = backend.get("sampling_config")
        runtime = backend.get("runtime")
        if (backend.get("backend") != "engine"
                or expected_model is None
                or backend.get("model_path") != expected_model
                or not _is_int(backend.get("max_ctx"))
                or backend.get("max_ctx") != expected_cell.get("ctx")
                or not isinstance(config, dict)
                or config.get("state") != "loaded"
                or config.get("do_sample") is not True
                or not isinstance(runtime, dict)
                or (expected_cell.get("kv_mode") is not None
                    and runtime.get("kv_mode") != expected_cell.get("kv_mode"))):
            errors.append("per-turn request_provenance backend does not match the manifest cell/model")
    sampling = report.get("sampling")
    resolved = sampling.get("resolved") if isinstance(sampling, dict) else None
    if not isinstance(resolved, dict):
        errors.append("per-turn request_provenance sampling is missing")
    else:
        temperature = resolved.get("temperature")
        top_p = resolved.get("top_p")
        min_p = resolved.get("min_p")
        sampling_ok = (
            _is_int(resolved.get("seed")) and resolved["seed"] == expected_seed
            and _is_int(resolved.get("max_tokens"))
            and resolved["max_tokens"] == sampling_spec.max_tokens
            and _is_int(resolved.get("top_k")) and resolved["top_k"] == sampling_spec.top_k
            and isinstance(resolved.get("stop"), list)
            and resolved["stop"] == list(sampling_spec.stop)
            and resolved.get("chat_mode") is True
            and type(resolved.get("repeat_penalty")) in (int, float)
            and resolved["repeat_penalty"] == 1.0
            and type(resolved.get("presence_penalty")) in (int, float)
            and resolved["presence_penalty"] == 0.0
            and type(resolved.get("frequency_penalty")) in (int, float)
            and resolved["frequency_penalty"] == 0.0
            and _matches_float(temperature, sampling_spec.temperature)
            and type(temperature) in (int, float) and float(temperature) > 0
            and _matches_float(top_p, sampling_spec.top_p)
            and type(top_p) in (int, float) and 0.0 < float(top_p) <= 1.0
            and _matches_float(min_p, sampling_spec.min_p)
            and type(min_p) in (int, float) and 0.0 <= float(min_p) < 1.0
        )
        if not sampling_ok:
            errors.append("per-turn request_provenance sampling does not match the manifest")
    origins = sampling.get("provenance") if isinstance(sampling, dict) else None
    fields = origins.get("fields") if isinstance(origins, dict) else None
    sources = (
        {
            item.get("field"): item.get("source") for item in fields
            if isinstance(item, dict) and isinstance(item.get("field"), str)
        }
        if isinstance(fields, list) else {}
    )
    if (not isinstance(fields, list) or len(fields) != 4
            or set(sources) != {"temperature", "top_p", "top_k", "min_p"}
            or any(value not in ("checkpoint_config", "engine_default")
                   for value in sources.values())):
        errors.append("per-turn request_provenance sampling origins are invalid")
    return errors


def _strict_pi_agent_proof_errors(row: dict[str, Any]) -> list[str]:
    proof = row.get("agent_proof")
    if not isinstance(proof, dict):
        return ["Pi agent_proof is missing"]
    errors: list[str] = []
    if set(proof) != {"version", "tools"}:
        errors.append("Pi agent_proof must contain only version and tools")
    if proof.get("version") != "1.10.0":
        errors.append("Pi agent_proof version must be 1.10.0")
    tools = proof.get("tools")
    if not isinstance(tools, list) or len(tools) != 2:
        errors.append("Pi agent_proof tools must be successful read and edit in that order")
        return errors
    call_ids: list[str] = []
    for index, expected_name in enumerate(("read", "edit")):
        tool = tools[index]
        if not isinstance(tool, dict):
            errors.append("Pi agent_proof tools must be tool event objects")
            continue
        required = {"toolCallId", "toolName", "isError", "ended_ms"}
        if not required <= set(tool) or not set(tool) <= required | {"args", "started_toolName"}:
            errors.append("Pi agent_proof tool does not match the native tool_event shape")
        call_id = tool.get("toolCallId")
        if not isinstance(call_id, str) or not call_id:
            errors.append("Pi agent_proof toolCallId must be a non-empty string")
        else:
            call_ids.append(call_id)
        if tool.get("toolName") != expected_name:
            errors.append("Pi agent_proof tools must be read then edit")
        if tool.get("isError") is not False:
            errors.append("Pi agent_proof tools must all be successful")
        ended_ms = tool.get("ended_ms")
        if not _finite_number(ended_ms) or ended_ms < 0:
            errors.append("Pi agent_proof tool ended_ms must be finite and non-negative")
        args = tool.get("args")
        if (not isinstance(args, dict)
                or args.get("path") not in ("index.html", "./index.html", "/workspace/index.html")
                or (index == 1 and (not _is_int(args.get("edit_count")) or args["edit_count"] != 1))):
            errors.append("Pi agent_proof must show a read and one replacement on index.html")
        if tool.get("started_toolName") != expected_name:
            errors.append("Pi agent_proof tool start and end must agree")
    if len(call_ids) == 2 and len(set(call_ids)) != 2:
        errors.append("Pi agent_proof toolCallId values must be distinct")
    return errors


def _strict_pi_replay_errors(turns: list[Any], row: dict[str, Any]) -> list[str]:
    proof = row.get("agent_proof")
    tools = proof.get("tools") if isinstance(proof, dict) else None
    if (len(turns) != 3 or not isinstance(tools, list) or len(tools) != 2
            or not all(isinstance(tool, dict) for tool in tools)):
        return ["Pi replay requires three turns and two executed tool calls"]
    assistant_calls, tool_results = [], []
    roles = ["system", "user"]
    for index, turn in enumerate(turns):
        if (not isinstance(turn, dict) or not isinstance(turn.get("request"), dict)
                or not isinstance(turn.get("response"), dict)):
            return ["Pi replay is missing request or response evidence"]
        request, response = turn["request"], turn["response"]
        if (request.get("roles") != roles or request.get("assistant_tool_calls") != assistant_calls
                or request.get("tool_call_associations") != tool_results):
            return [f"Pi turn {index} does not replay the preceding executed calls"]
        if index == 2:
            if response.get("tool_calls") != []:
                return ["Pi final turn cannot emit tool calls"]
            break
        call_id, name = tools[index].get("toolCallId"), tools[index].get("toolName")
        if response.get("tool_calls") != [{"index": 0, "id": call_id, "name": name}]:
            return [f"Pi turn {index} wire call does not match its executed tool"]
        assistant_calls.append({"message_index": len(roles), "id": call_id, "name": name})
        tool_results.append({"message_index": len(roles) + 1, "tool_call_id": call_id,
                             "assistant_message_index": len(roles), "name": name})
        roles.extend(("assistant", "tool"))
    return []


def _strict_pi_episode_evidence_errors(
    row: dict[str, Any], *, expected_seed: Any, sampling_spec: Any,
    expected_cell: dict[str, Any], checkpoint_path: str | None,
) -> list[str]:
    errors: list[str] = []
    turns = row.get("wire_turns")
    if not isinstance(turns, list):
        errors.append("Pi wire_turns must be the native request list")
        turns = []
    elif len(turns) != 3:
        errors.append("Pi wire_turns must contain exactly 3 turns")
    expected_reasons = ("tool_calls", "tool_calls", "stop")
    models: list[str] = []
    usage_totals: list[dict[str, int] | None] = []
    previous_prompt_tokens: int | None = None
    for index, turn in enumerate(turns):
        if not isinstance(turn, dict):
            errors.append("Pi wire turn must be an object")
            usage_totals.append(None)
            previous_prompt_tokens = None
            continue
        required_record = {
            "path", "errors", "index", "request_bytes", "request", "response",
            "request_provenance", "candidate_reported_stats",
        }
        if set(turn) != required_record:
            errors.append("Pi wire turn does not match the native relay request record")
        if turn.get("path") != "/v1/chat/completions":
            errors.append("Pi wire turn path must be /v1/chat/completions")
        if turn.get("errors") != []:
            errors.append("Pi wire turn errors must be empty")
        if not _is_int(turn.get("index")) or turn.get("index") != index:
            errors.append("Pi wire turn index must match its order")
        request = turn.get("request")
        errors.extend(
            _strict_pi_request_errors(request, expected_seed=expected_seed,
                                      max_tokens=sampling_spec.max_tokens)
        )
        if isinstance(request, dict):
            if isinstance(request.get("model"), str) and request["model"]:
                models.append(request["model"])
            if (not _is_int(turn.get("request_bytes"))
                    or turn.get("request_bytes") != request.get("request_bytes")):
                errors.append("Pi wire turn request_bytes must match its request evidence")
        expected_reason = expected_reasons[index] if index < 3 else None
        response = turn.get("response")
        response_errors, totals = _strict_pi_response_errors(
            response, expected_finish_reason=expected_reason,
            max_tokens=sampling_spec.max_tokens,
        )
        errors.extend(response_errors)
        usage_totals.append(totals)
        stats = turn.get("candidate_reported_stats")
        errors.extend(
            _strict_pi_candidate_stats_errors(
                stats, totals,
                max_tokens=sampling_spec.max_tokens,
                turn_index=index,
                previous_prompt_tokens=previous_prompt_tokens,
            )
        )
        if (isinstance(stats, dict) and _is_int(stats.get("prompt_tokens"))
                and stats["prompt_tokens"] > 0):
            previous_prompt_tokens = stats["prompt_tokens"]
        else:
            previous_prompt_tokens = None
        errors.extend(
            _strict_pi_provenance_errors(
                turn.get("request_provenance"), expected_seed=expected_seed,
                sampling_spec=sampling_spec, expected_cell=expected_cell,
                checkpoint_path=checkpoint_path,
            )
        )
    if len(set(models)) > 1:
        errors.append("Pi wire turn models must agree")
    errors.extend(_strict_pi_agent_proof_errors(row))
    errors.extend(_strict_pi_replay_errors(turns, row))
    if row.get("finish_reason") != "stop":
        errors.append("Pi episode final finish_reason must be stop")
    top_provenance = row.get("request_provenance")
    if not isinstance(top_provenance, dict):
        errors.append("Pi request_provenance is missing")
    elif turns and isinstance(turns[-1], dict) and turns[-1].get("request_provenance") != top_provenance:
        errors.append("Pi request_provenance must match the final wire turn provenance")
    aggregate = row.get("usage_reported")
    if (not isinstance(aggregate, dict)
            or set(aggregate) != {"prompt_tokens", "completion_tokens", "total_tokens"}):
        errors.append("Pi usage_reported must be the 3-key aggregate token usage")
    elif len(turns) != 3 or any(totals is None for totals in usage_totals):
        errors.append("Pi usage_reported cannot be summed from valid wire turn usages")
    else:
        sums = {
            key: sum(totals[key] for totals in usage_totals if totals is not None)
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")
        }
        if any(not _is_int(aggregate.get(key)) or aggregate[key] != sums[key]
               for key in sums):
            errors.append("Pi usage_reported must equal the sum of the 3 response usages")
    return errors


def _episode_evidence_errors(
    row: dict[str, Any], family: str, *, expected_seed: Any = None,
    sampling_spec: Any = None, expected_cell: dict[str, Any] | None = None,
    checkpoint_path: str | None = None,
) -> list[str]:
    errors: list[str] = []
    if not _is_sha256_hex(row.get("artifact_sha256")):
        errors.append("artifact_sha256 is not a sha256 hex digest")
    if not _finite_number(row.get("elapsed_ms")) or row["elapsed_ms"] <= 0:
        errors.append("elapsed_ms must be finite and positive")
    if family == "pi_html":
        if sampling_spec is None or expected_seed is None:
            errors.append("canonical Pi evidence requires manifest sampling and seed context")
        else:
            errors.extend(
                _strict_pi_episode_evidence_errors(
                    row, expected_seed=expected_seed, sampling_spec=sampling_spec,
                    expected_cell=expected_cell or {}, checkpoint_path=checkpoint_path,
                )
            )
    else:
        if not isinstance(row.get("request_provenance"), dict):
            errors.append("request_provenance is missing")
        if row.get("finish_reason") != "stop":
            errors.append("finish_reason must be stop")
        if family in ("decode", "prefill"):
            report = row.get("candidate_reported_stats")
            prompt = report.get("prompt_tokens") if isinstance(report, dict) else None
            prefilled = report.get("prefilled_tokens") if isinstance(report, dict) else None
            cached = report.get("cached_prompt_tokens", 0) if isinstance(report, dict) else None
            if (not isinstance(report, dict)
                    or not _is_int(prompt) or prompt <= 0
                    or not _is_int(prefilled) or prefilled < 0
                    or not _is_int(cached) or cached < 0
                    or prefilled + cached != prompt
                    or cached != 0):
                errors.append("canonical text stats must show full prompt prefill")
            ttft = row.get("ttft_visible_ms")
            stream_stats = row.get("stream_stats")
            last_visible = stream_stats.get("last_visible_ms") if isinstance(stream_stats, dict) else None
            elapsed = row.get("elapsed_ms")
            if (not all(_finite_number(value) for value in (ttft, last_visible, elapsed))
                    or not (0.0 < float(ttft) <= float(last_visible) <= float(elapsed))):
                errors.append(
                    "canonical text timing must satisfy 0 < ttft_visible_ms <= "
                    "stream_stats.last_visible_ms <= elapsed_ms"
                )
    return errors


def _official_receipt_errors(receipt: dict[str, Any]) -> list[str]:
    """Cross-check official receipt summaries against their embedded rows and manifest.

    This proves internal consistency only. It cannot authenticate a caller-supplied
    receipt: a forger can fabricate a self-consistent manifest, episodes, and
    summary. Authenticity requires the external manifest/anchor verification at
    run time plus pinning the receipt bytes outside the receipt itself.
    """
    errors: list[str] = []
    manifest = receipt.get("manifest")
    if not isinstance(manifest, dict):
        errors.append("official receipt missing manifest snapshot")
        return errors
    from .trust import (
        TrustError, cells_from_manifest, fresh_split_from_manifest, policy_from_manifest,
        sampling_from_manifest, validate_manifest,
    )
    try:
        validate_manifest(manifest, Path("/inkwell-trust/manifest.json"), Path("/inkwell-candidate"))
    except TrustError as exc:
        errors.append(f"official receipt manifest snapshot invalid: {exc}")
        return errors
    try:
        cell_specs = cells_from_manifest(manifest)
        sampling_spec = sampling_from_manifest(manifest)
        policy_spec = policy_from_manifest(manifest)
    except (KeyError, TypeError, ValueError, TrustError) as exc:
        errors.append(f"official receipt manifest cells/sampling/policy invalid: {exc}")
        return errors
    expected_cell_list = [
        {
            "name": cell.name,
            "profile": cell.profile,
            "ctx": cell.ctx,
            "effort": cell.effort,
            "kv_mode": cell.kv_mode,
        }
        for cell in cell_specs
    ]
    expected_cell_by_name = {cell["name"]: cell for cell in expected_cell_list}
    expected_sampling = {
        "temperature": sampling_spec.temperature,
        "top_p": sampling_spec.top_p,
        "top_k": sampling_spec.top_k,
        "min_p": sampling_spec.min_p,
        "max_tokens": sampling_spec.max_tokens,
        "seed_base": sampling_spec.seed_base,
        "stop": list(sampling_spec.stop),
    }
    expected_policy = {
        "timeout_s": policy_spec.timeout_s,
        "max_output_bytes": policy_spec.max_output_bytes,
        "server_startup_timeout_s": policy_spec.server_startup_timeout_s,
        "serve_tasks_per_round": policy_spec.serve_tasks_per_round,
    }
    manifest_suite = manifest["suite"]
    manifest_suite_name = manifest_suite.get("name")
    manifest_surface = manifest["surface"]
    manifest_baseline_sha = manifest["baseline"]["binary_sha256"]
    manifest_checkpoint_sha = manifest["model"]["checkpoint_sha256"]

    fresh_spec = fresh_split_from_manifest(manifest)
    calibration_tasks: list[dict[str, Any]] | None = None
    try:
        calibration_tasks = _expected_tasks_from_manifest(manifest)
    except (ValueError, TypeError) as exc:
        errors.append(f"official manifest suite cannot generate task rows: {exc}")
    calibration_names = [cell["name"] for cell in expected_cell_list]
    evaluated_cell_list = list(expected_cell_list)
    evaluated_cell_by_name = dict(expected_cell_by_name)
    cell_task_rows: dict[str, list[dict[str, Any]] | None] = {
        name: calibration_tasks for name in calibration_names
    }
    split_expected: dict[str, dict[str, Any]] = {}
    combined_qualification_tasks: list[dict[str, Any]] | None = (
        list(calibration_tasks) if calibration_tasks is not None else None
    )
    splits = receipt.get("splits")
    if fresh_spec is None:
        if splits is not None:
            errors.append("official receipt contains splits but manifest has no fresh split")
    elif not isinstance(splits, dict):
        errors.append("official receipt missing splits block required by manifest fresh split")
    else:
        if set(splits) != {"calibration", "fresh"}:
            errors.append("official receipt splits must contain exactly calibration and fresh rows")
        fresh_names = [f"fresh:{name}" for name in calibration_names]
        fresh_cells = [{**cell, "name": f"fresh:{cell['name']}"} for cell in expected_cell_list]
        evaluated_cell_list = expected_cell_list + fresh_cells
        evaluated_cell_by_name = {cell["name"]: cell for cell in evaluated_cell_list}
        for name in fresh_names:
            cell_task_rows[name] = None
        calibration_block = splits.get("calibration")
        if isinstance(calibration_block, dict):
            if calibration_block.get("name") != "calibration":
                errors.append("splits.calibration.name must be 'calibration'")
            if calibration_block.get("cell_names") != calibration_names:
                errors.append("splits.calibration.cell_names do not match manifest cells")
            split_suite = calibration_block.get("suite")
            if not isinstance(split_suite, dict):
                errors.append("splits.calibration.suite missing")
            elif calibration_tasks is not None:
                if split_suite.get("name") != manifest_suite_name:
                    errors.append("splits.calibration.suite.name does not match task suite name")
                if split_suite.get("suite_seed") != manifest_suite.get("suite_seed"):
                    errors.append("splits.calibration.suite seed does not match manifest suite seed")
                if split_suite.get("task_count") != manifest_suite.get("task_count"):
                    errors.append("splits.calibration.suite.task_count does not match manifest task count")
                if split_suite.get("families") != manifest_suite.get("families"):
                    errors.append("splits.calibration.suite.families do not match manifest suite families")
                stored_split_tasks = split_suite.get("tasks")
                if not isinstance(stored_split_tasks, list):
                    errors.append("splits.calibration.suite.tasks must be a list")
                else:
                    _task_row_errors(errors, stored_split_tasks, calibration_tasks)
            _qualification_row_errors(
                errors, "splits.calibration.qualification",
                calibration_block.get("qualification"), calibration_tasks,
                suite_name=manifest_suite_name,
            )
            split_expected["calibration"] = {
                "cells": calibration_names,
                "block": calibration_block,
                "tasks": calibration_tasks,
            }
        else:
            errors.append("official receipt splits.calibration missing")
        fresh_block = splits.get("fresh")
        if isinstance(fresh_block, dict):
            if fresh_block.get("name") != "fresh":
                errors.append("splits.fresh.name must be 'fresh'")
            if fresh_block.get("seed_source") != fresh_spec.seed_source:
                errors.append("splits.fresh.seed_source does not match manifest fresh split")
            if fresh_block.get("cell_names") != fresh_names:
                errors.append("splits.fresh.cell_names do not match manifest cell profiles")
            fresh_seed = fresh_block.get("suite_seed")
            if not _is_int(fresh_seed):
                errors.append("splits.fresh.suite_seed must be an integer")
            elif fresh_seed == manifest_suite.get("suite_seed"):
                errors.append("splits.fresh.suite_seed must differ from the calibration suite seed")
            fresh_suite = fresh_block.get("suite")
            fresh_tasks: list[dict[str, Any]] | None = None
            if not isinstance(fresh_suite, dict):
                errors.append("splits.fresh.suite missing")
            else:
                if fresh_suite.get("name") != manifest_suite_name:
                    errors.append("splits.fresh.suite.name does not match task suite name")
                if fresh_suite.get("suite_seed") != fresh_seed:
                    errors.append("splits.fresh.suite seed does not match splits.fresh.suite_seed")
                if fresh_suite.get("task_count") != fresh_spec.task_count:
                    errors.append("splits.fresh.suite.task_count does not match manifest fresh split")
                if fresh_suite.get("families") != list(fresh_spec.families):
                    errors.append("splits.fresh.suite.families do not match manifest fresh split")
                try:
                    fresh_tasks = _expected_tasks_for_suite(fresh_suite, sampling_spec.seed_base)
                except (ValueError, TypeError) as exc:
                    errors.append(f"splits.fresh suite cannot generate task rows: {exc}")
                if fresh_tasks is not None:
                    stored_fresh_tasks = fresh_suite.get("tasks")
                    if not isinstance(stored_fresh_tasks, list):
                        errors.append("splits.fresh.suite.tasks must be a list")
                    else:
                        _task_row_errors(errors, stored_fresh_tasks, fresh_tasks)
            for name in fresh_names:
                cell_task_rows[name] = fresh_tasks
            if calibration_tasks is not None and fresh_tasks is not None:
                combined_qualification_tasks = calibration_tasks + fresh_tasks
            _qualification_row_errors(
                errors, "splits.fresh.qualification",
                fresh_block.get("qualification"), fresh_tasks,
                suite_name=manifest_suite_name,
            )
            split_expected["fresh"] = {
                "cells": fresh_names,
                "block": fresh_block,
                "tasks": fresh_tasks,
            }
        else:
            errors.append("official receipt splits.fresh missing")

    provenance = receipt.get("provenance")
    checkpoint_path: str | None = None
    if not isinstance(provenance, dict):
        errors.append("official receipt missing provenance block")
    else:
        if provenance.get("surface") != manifest_surface:
            errors.append("provenance.surface does not match manifest surface")
        if provenance.get("cells") != evaluated_cell_list:
            errors.append("provenance.cells does not match manifest cells/profiles")
        if provenance.get("sampling") != expected_sampling:
            errors.append("provenance.sampling does not match manifest sampling")
        if provenance.get("policy") != expected_policy:
            errors.append("provenance.policy does not match manifest policy")
        checkpoint_block = provenance.get("checkpoint")
        if isinstance(checkpoint_block, dict) and isinstance(checkpoint_block.get("path"), str):
            checkpoint_path = checkpoint_block["path"]

    trust = receipt.get("trust")
    if isinstance(trust, dict):
        if trust.get("baseline_binary_sha256_expected") != manifest_baseline_sha:
            errors.append("trust.baseline_binary_sha256_expected does not match manifest baseline hash")
        if trust.get("checkpoint_sha256_expected") != manifest_checkpoint_sha:
            errors.append("trust.checkpoint_sha256_expected does not match manifest checkpoint hash")
        if trust.get("grader_files_verified") is not True:
            errors.append("official receipt trust.grader_files_verified must be true")
        if isinstance(provenance, dict):
            prov_baseline = provenance.get("baseline_binary")
            if not isinstance(prov_baseline, dict):
                errors.append("provenance.baseline_binary missing")
            else:
                if prov_baseline.get("sha256") != trust.get("baseline_binary_sha256_actual"):
                    errors.append("provenance.baseline_binary.sha256 does not match trust baseline actual hash")
                if prov_baseline.get("expected_sha256") != trust.get("baseline_binary_sha256_expected"):
                    errors.append("provenance.baseline_binary.expected_sha256 does not match trust expected hash")
                if prov_baseline.get("matches_expected_sha256") is not True:
                    errors.append("provenance.baseline_binary does not declare a manifest hash match")
            prov_candidate = provenance.get("candidate_binary")
            if not isinstance(prov_candidate, dict):
                errors.append("provenance.candidate_binary missing")
            elif prov_candidate.get("sha256") != trust.get("candidate_binary_sha256"):
                errors.append("provenance.candidate_binary.sha256 does not match trust candidate hash")
            prov_checkpoint = provenance.get("checkpoint")
            if not isinstance(prov_checkpoint, dict):
                errors.append("provenance.checkpoint missing")
            else:
                if prov_checkpoint.get("sha256") != trust.get("checkpoint_sha256_actual"):
                    errors.append("provenance.checkpoint.sha256 does not match trust checkpoint actual hash")
                if prov_checkpoint.get("expected_sha256") != trust.get("checkpoint_sha256_expected"):
                    errors.append("provenance.checkpoint.expected_sha256 does not match trust expected hash")
                if prov_checkpoint.get("matches_expected_sha256") is not True:
                    errors.append("provenance.checkpoint does not declare a manifest hash match")
    cert = receipt.get("certification")
    if isinstance(trust, dict) and isinstance(cert, dict):
        for key in ("manifest_path", "manifest_sha256", "anchor_path", "anchor_sha256"):
            if cert.get(key) != trust.get(key):
                errors.append(f"certification.{key} does not match trust.{key}")

    suite = receipt.get("suite")
    if not isinstance(suite, dict):
        errors.append("official receipt missing suite block")
    else:
        if suite.get("name") != manifest_suite_name:
            errors.append(
                f"suite.name {suite.get('name')!r} does not match {manifest_suite_name!r}"
            )
        if suite.get("suite_seed") != manifest_suite.get("suite_seed"):
            errors.append("suite.suite_seed does not match manifest suite seed")
        if suite.get("task_count") != manifest_suite.get("task_count"):
            errors.append("suite.task_count does not match manifest task count")
        if suite.get("families") != manifest_suite.get("families"):
            errors.append("suite.families do not match manifest suite families")
        stored_tasks = suite.get("tasks")
        if calibration_tasks is not None:
            if not isinstance(stored_tasks, list):
                errors.append("official receipt suite.tasks must be a list")
            else:
                _task_row_errors(errors, stored_tasks, calibration_tasks)

    qualification = receipt.get("qualification")
    _qualification_row_errors(
        errors, "qualification", qualification, combined_qualification_tasks,
        suite_name=manifest_suite_name,
    )

    cells = receipt.get("cells")
    if not isinstance(cells, dict) or not cells:
        return errors
    expected_names = [cell["name"] for cell in evaluated_cell_list]
    missing_cells = [name for name in expected_names if name not in cells]
    extra_cells = sorted(name for name in cells if name not in evaluated_cell_by_name)
    if missing_cells:
        errors.append(f"cells is missing manifest cell rows: {missing_cells}")
    if extra_cells:
        errors.append(f"cells contains unexpected cell rows: {extra_cells}")

    recomputed_comparisons: dict[str, dict[str, Any]] = {}
    for name in expected_names:
        if name not in cells:
            continue
        cell = cells[name]
        if not isinstance(cell, dict):
            continue
        expected_cell = evaluated_cell_by_name[name]
        cell_expected_tasks = cell_task_rows.get(name)
        stored_cell = cell.get("cell")
        if not isinstance(stored_cell, dict):
            errors.append(f"cells.{name}.cell metadata missing")
        else:
            if stored_cell.get("profile") != expected_cell["profile"]:
                errors.append(
                    f"cells.{name}.cell has incompatible cell profile {stored_cell.get('profile')!r}; "
                    f"manifest declares {expected_cell['profile']!r}"
                )
            if stored_cell != expected_cell:
                errors.append(
                    f"cells.{name}.cell metadata does not match manifest cell {expected_cell!r}"
                )
        if cell.get("surface") != manifest_surface:
            errors.append(
                f"cells.{name}.surface {cell.get('surface')!r} does not match manifest surface "
                f"{manifest_surface!r}"
            )
        alternating = cell.get("alternating_order")
        if not isinstance(alternating, bool):
            errors.append(f"cells.{name}.alternating_order must be a boolean")
        episodes = cell.get("episodes")
        rows_by_variant: dict[str, list[Any]] = {}
        episodes_ok = isinstance(episodes, dict)
        if not episodes_ok:
            errors.append(f"cells.{name}.episodes missing")
        else:
            for variant in ("baseline", "candidate"):
                rows = episodes.get(variant)
                if not isinstance(rows, list):
                    errors.append(f"cells.{name}.episodes.{variant} must be a list")
                    episodes_ok = False
                    continue
                if not all(isinstance(row, dict) for row in rows):
                    errors.append(f"cells.{name}.episodes.{variant} rows must be objects")
                    episodes_ok = False
                rows_by_variant[variant] = rows
                if cell_expected_tasks is None:
                    continue
                if len(rows) != len(cell_expected_tasks):
                    errors.append(
                        f"cells.{name}.episodes.{variant} row count {len(rows)} does not match "
                        f"generated task_count {len(cell_expected_tasks)} (omitted or extra episode row)"
                    )
                    episodes_ok = False
                for index, expected_task in enumerate(cell_expected_tasks):
                    if index >= len(rows):
                        break
                    row = rows[index]
                    if not isinstance(row, dict):
                        continue
                    if row.get("task_id") != expected_task["id"]:
                        errors.append(
                            f"cells.{name}.episodes.{variant}[{index}] task row mismatch: "
                            f"expected {expected_task['id']!r}, got {row.get('task_id')!r} "
                            "(omitted or swapped task row)"
                        )
                        episodes_ok = False
                    if row.get("seed") != expected_task["request_seed"]:
                        errors.append(
                            f"cells.{name}.episodes.{variant}[{index}] seed mismatch for "
                            f"{expected_task['id']}: expected request seed "
                            f"{expected_task['request_seed']!r}, got {row.get('seed')!r}"
                        )
                        episodes_ok = False
                    if row.get("variant") != variant:
                        errors.append(
                            f"cells.{name}.episodes.{variant}[{index}] variant {row.get('variant')!r} "
                            f"does not match row bucket {variant!r}"
                        )
                        episodes_ok = False
                    if row.get("task_family") != expected_task["family"]:
                        errors.append(
                            f"cells.{name}.episodes.{variant}[{index}] task_family mismatch for "
                            f"{expected_task['id']}"
                        )
                        episodes_ok = False
                    oracle = row.get("oracle")
                    passed = (row.get("status") == "ok" and row.get("error") is None
                              and isinstance(oracle, dict) and oracle.get("evaluated") is True
                              and oracle.get("passed") is True and oracle.get("failed_check_count") == 0)
                    if row.get("resolved") is not passed:
                        errors.append(f"cells.{name}.episodes.{variant}[{index}] resolution contradicts oracle or status")
                        episodes_ok = False
                    if passed and _episode_evidence_errors(
                        row, expected_task["family"],
                        expected_seed=expected_task.get("request_seed"),
                        sampling_spec=sampling_spec,
                        expected_cell=evaluated_cell_by_name.get(name),
                        checkpoint_path=checkpoint_path,
                    ):
                        errors.append(f"cells.{name}.episodes.{variant}[{index}] resolved without complete episode evidence")
                        episodes_ok = False
        if cell_expected_tasks is not None and manifest_suite_name in CANONICAL_SUITE_FAMILIES:
            errors.extend(_canonical_session_errors(
                name, cell, rows_by_variant, cell_expected_tasks,
                policy=manifest.get("policy"), surface=manifest_surface,
            ))
        if cell_expected_tasks is None or not episodes_ok:
            continue
        baseline_rows = rows_by_variant.get("baseline", [])
        candidate_rows = rows_by_variant.get("candidate", [])
        pairing_issues: list[str] = []
        for row in baseline_rows + candidate_rows:
            row_error = row.get("error")
            if isinstance(row_error, dict) and row_error.get("category") == "contract_mismatch":
                pairing_issues.append(f"{row.get('task_id')} failed runtime contract validation")
        if manifest_suite_name in CANONICAL_SUITE_FAMILIES:
            pairing_issues.extend(canonical_preparation_issues(baseline_rows + candidate_rows))
        if alternating is not True and len(cell_expected_tasks) > 1:
            pairing_issues.append("task order did not alternate between variants")
        policy = manifest["policy"]
        quality_margin = policy.get("quality_margin_tasks", 0)
        threshold = policy.get("speedup_threshold_pct", 0.0)
        if not _is_int(quality_margin) or not _finite_number(threshold):
            errors.append("official manifest policy quality/speedup margins are invalid")
            continue
        try:
            recomputed = compare_cell(
                baseline_eps=baseline_rows,
                candidate_eps=candidate_rows,
                task_public=cell_expected_tasks,
                quality_margin_tasks=quality_margin,
                speedup_threshold_pct=float(threshold),
                pairing_issues=pairing_issues,
            )
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"cells.{name}.comparison could not be recomputed: {exc}")
            continue
        recomputed_comparisons[name] = recomputed
        stored_comparison = cell.get("comparison")
        if not isinstance(stored_comparison, dict):
            errors.append(f"cells.{name}.comparison missing")
            continue
        if stored_comparison != recomputed:
            errors.append(
                f"cells.{name}.comparison does not match recomputation from episode rows "
                "(summary tampering)"
            )
            if stored_comparison.get("verdict") != recomputed.get("verdict"):
                errors.append(
                    f"cells.{name}.comparison.verdict forged: stored "
                    f"{stored_comparison.get('verdict')!r}, recomputed {recomputed.get('verdict')!r}"
                )
            if stored_comparison.get("metrics") != recomputed.get("metrics"):
                errors.append(
                    f"cells.{name}.comparison.metrics do not match recomputation from episode rows"
                )
            if stored_comparison.get("contract_match") != recomputed.get("contract_match"):
                errors.append(
                    f"cells.{name}.comparison.contract_match does not match recomputation"
                )
            if stored_comparison.get("reasons") != recomputed.get("reasons"):
                errors.append(f"cells.{name}.comparison.reasons do not match recomputation")

    if (not missing_cells and not extra_cells
            and set(recomputed_comparisons) == set(expected_names)):
        recomputed_overall = overall_verdict(recomputed_comparisons)
        if split_expected:
            split_recomputed_verdicts: dict[str, str] = {}
            for split_name in ("calibration", "fresh"):
                split_info = split_expected.get(split_name)
                if split_info is None:
                    continue
                split_cell_names = split_info["cells"]
                if not all(cell_name in recomputed_comparisons for cell_name in split_cell_names):
                    split_recomputed_verdicts = {}
                    break
                split_overall = overall_verdict({
                    cell_name: recomputed_comparisons[cell_name]
                    for cell_name in split_cell_names
                })
                split_recomputed_verdicts[split_name] = split_overall["verdict"]
                split_block = split_info["block"]
                if split_block.get("verdict") != split_overall["verdict"]:
                    errors.append(
                        f"splits.{split_name}.verdict {split_block.get('verdict')!r} does not "
                        f"match recomputed split verdict {split_overall['verdict']!r}"
                    )
            if (len(split_recomputed_verdicts) == len(split_expected)
                    and {"calibration", "fresh"} <= set(split_recomputed_verdicts)):
                split_accepts = [
                    split_recomputed_verdicts[name].startswith("ACCEPT")
                    for name in ("calibration", "fresh")
                ]
                if recomputed_overall["verdict"].startswith("ACCEPT") and not all(split_accepts):
                    rejected_splits = [
                        f"{name}={split_recomputed_verdicts[name]}"
                        for name in ("calibration", "fresh")
                        if not split_recomputed_verdicts[name].startswith("ACCEPT")
                    ]
                    recomputed_overall = {
                        "verdict": "REJECT (MULTI_CELL_FAILURE)",
                        "reasons": [
                            *recomputed_overall.get("reasons", []),
                            "combined ACCEPT blocked; split rejections: "
                            + ", ".join(rejected_splits),
                        ],
                        "cell_verdicts": recomputed_overall.get("cell_verdicts", {}),
                    }
        if receipt.get("overall") != recomputed_overall:
            errors.append("receipt.overall does not match recomputed overall verdict from cell rows")
        expected_verdict = recomputed_overall["verdict"]
        if receipt.get("verdict") != expected_verdict:
            errors.append(
                f"receipt.verdict {receipt.get('verdict')!r} does not match recomputed overall "
                f"verdict {expected_verdict!r}"
            )
        expected_status = "pass" if expected_verdict.startswith("ACCEPT") else "fail"
        if receipt.get("status") != expected_status:
            errors.append(
                f"official receipt status {receipt.get('status')!r} does not match recomputed "
                f"status {expected_status!r}"
            )
    return errors


def receipt_schema_errors(receipt: Any) -> list[str]:
    """Validate the versioned receipt contract and internal consistency.

    This is a structural/consistency check, not receipt authentication. A caller
    can construct a fully self-consistent receipt; official trust comes from the
    external manifest/anchor check at run time and pinning receipt bytes outside
    the receipt.
    """
    errors: list[str] = []
    if not isinstance(receipt, dict):
        return ["receipt must be a JSON object"]
    if receipt.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"unsupported schema_version {receipt.get('schema_version')!r}")
    kind = receipt.get("kind")
    if kind not in (KIND_OFFICIAL, KIND_DIAGNOSTIC):
        errors.append(f"unknown receipt kind {kind!r}")
    if kind == KIND_OFFICIAL:
        if receipt.get("official") is not True:
            errors.append("official receipt must set official=true")
        cert = receipt.get("certification")
        if not isinstance(cert, dict):
            errors.append("official receipt missing certification block")
        else:
            if cert.get("trust_anchor_verified") is not True:
                errors.append("official receipt missing verified trust anchor")
            if cert.get("manifest_independent_of_candidate") is not True:
                errors.append("official receipt missing independent manifest declaration")
            if not isinstance(cert.get("not_certified"), list) or not cert.get("not_certified"):
                errors.append("official receipt must list what is not certified")
            if cert.get("protocol_valid") is not True:
                errors.append("official receipt protocol not valid")
        trust = receipt.get("trust")
        if not isinstance(trust, dict):
            errors.append("official receipt missing trust block")
        else:
            for key in ("manifest_sha256", "anchor_sha256", "baseline_binary_sha256_expected",
                        "baseline_binary_sha256_actual", "checkpoint_sha256_expected",
                        "checkpoint_sha256_actual"):
                if not _is_sha256_hex(trust.get(key)):
                    errors.append(f"official trust.{key} must be a sha256 hex digest")
            if trust.get("baseline_binary_sha256_expected") != trust.get("baseline_binary_sha256_actual"):
                errors.append("baseline binary hash does not match the official manifest")
            if trust.get("checkpoint_sha256_expected") != trust.get("checkpoint_sha256_actual"):
                errors.append("checkpoint hash does not match the official manifest")
    elif kind == KIND_DIAGNOSTIC:
        if receipt.get("official") is not False:
            errors.append("diagnostic receipt must set official=false")
        cert = receipt.get("certification")
        if isinstance(cert, dict) and cert.get("official") is True:
            errors.append("diagnostic receipt cannot claim official certification")
    verdict = receipt.get("verdict")
    if not isinstance(verdict, str) or not (
        verdict.startswith("ACCEPT") or verdict.startswith("REJECT") or verdict.startswith("DIAGNOSTIC")
    ):
        errors.append(f"invalid verdict {verdict!r}")
    if kind == KIND_OFFICIAL and isinstance(verdict, str) and verdict.startswith("DIAGNOSTIC"):
        errors.append("official receipt cannot carry a diagnostic verdict")
    cells = receipt.get("cells")
    if not isinstance(cells, dict) or not cells:
        errors.append("receipt must contain a non-empty cells object")
    else:
        for cell_name, cell in cells.items():
            if not isinstance(cell, dict):
                errors.append(f"cells.{cell_name} must be an object")
                continue
            comp = cell.get("comparison")
            if not isinstance(comp, dict):
                errors.append(f"cells.{cell_name}.comparison missing")
                continue
            metrics = comp.get("metrics")
            if not isinstance(metrics, dict):
                errors.append(f"cells.{cell_name}.comparison.metrics missing")
                continue
            base = metrics.get("baseline")
            cand = metrics.get("candidate")
            if not isinstance(base, dict) or not isinstance(cand, dict):
                errors.append(f"cells.{cell_name}.comparison.metrics missing baseline/candidate")
                continue
            if base.get("resolved") == 0 and comp.get("verdict", "").startswith("ACCEPT"):
                errors.append(f"cells.{cell_name}: accepted with zero baseline resolutions")
            if cand.get("resolved") == 0 and comp.get("verdict", "").startswith("ACCEPT"):
                errors.append(f"cells.{cell_name}: accepted with zero candidate resolutions")
            if (isinstance(base.get("resolved"), int) and isinstance(cand.get("resolved"), int)
                    and cand["resolved"] < base["resolved"] and comp.get("verdict", "").startswith("ACCEPT")):
                errors.append(f"cells.{cell_name}: accepted despite lower quality than baseline")
    if kind == KIND_OFFICIAL:
        errors.extend(_official_receipt_errors(receipt))
    errors.extend(_walk_non_finite(receipt))
    return errors


def validate_receipt(receipt: Any) -> dict[str, Any]:
    errors = receipt_schema_errors(receipt)
    if errors:
        raise ReceiptValidationError("; ".join(errors))
    return receipt


def diagnostic_receipt_block(*, baseline_bin: str, candidate_bin: str, model: str,
                             baseline_sha256: str, candidate_sha256: str,
                             checkpoint_sha256: str, label: str | None) -> dict[str, Any]:
    return {
        "official": False,
        "label": label,
        "note": "Diagnostic run only. Never cite as an official Inkwell result.",
        "baseline_binary": {"path": baseline_bin, "sha256": baseline_sha256},
        "candidate_binary": {"path": candidate_bin, "sha256": candidate_sha256},
        "checkpoint_sha256": checkpoint_sha256,
        "evaluator_version": EVALUATOR_VERSION,
    }
