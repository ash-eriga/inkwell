"""Paired scoring, verdicts, and versioned receipt validation."""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

from . import (
    EVALUATOR_VERSION, KIND_DIAGNOSTIC, KIND_OFFICIAL, SCHEMA_VERSION, TASK_SUITE_NAME,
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
    if delta > threshold + eps:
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


def _qualification_row_errors(
    errors: list[str], prefix: str, qualification: Any, expected_tasks: list[dict[str, Any]] | None,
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
    for index, row in enumerate(qualification_tasks):
        if isinstance(row, dict) and row.get("qualified") is not True:
            errors.append(f"{prefix}.tasks[{index}] is not qualified")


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
                if split_suite.get("name") != TASK_SUITE_NAME:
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
                if fresh_suite.get("name") != TASK_SUITE_NAME:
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
            )
            split_expected["fresh"] = {
                "cells": fresh_names,
                "block": fresh_block,
                "tasks": fresh_tasks,
            }
        else:
            errors.append("official receipt splits.fresh missing")

    provenance = receipt.get("provenance")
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
        if suite.get("name") != TASK_SUITE_NAME:
            errors.append(f"suite.name {suite.get('name')!r} does not match {TASK_SUITE_NAME!r}")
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
    _qualification_row_errors(errors, "qualification", qualification, combined_qualification_tasks)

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
                    if passed and (
                        not _is_sha256_hex(row.get("artifact_sha256"))
                        or not isinstance(row.get("request_provenance"), dict)
                        or row.get("finish_reason") != "stop"
                        or not _finite_number(row.get("elapsed_ms"))
                        or row["elapsed_ms"] <= 0
                    ):
                        errors.append(f"cells.{name}.episodes.{variant}[{index}] resolved without complete episode evidence")
                        episodes_ok = False
        if cell_expected_tasks is None or not episodes_ok:
            continue
        baseline_rows = rows_by_variant.get("baseline", [])
        candidate_rows = rows_by_variant.get("candidate", [])
        pairing_issues: list[str] = []
        for row in baseline_rows + candidate_rows:
            row_error = row.get("error")
            if isinstance(row_error, dict) and row_error.get("category") == "contract_mismatch":
                pairing_issues.append(f"{row.get('task_id')} failed runtime contract validation")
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
