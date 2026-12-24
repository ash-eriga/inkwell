"""Paired baseline/candidate evaluation loop and receipt assembly."""

from __future__ import annotations

import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import (
    CANONICAL_STARTUP_CAP_S, EVALUATOR_VERSION, KIND_DIAGNOSTIC, KIND_MANIFEST,
    KIND_OFFICIAL, SCHEMA_VERSION, get_suite_name,
)
from .oracle import qualify_and_evaluate
from .protocol import (
    CellSpec, Episode, PolicySpec, SamplingSpec, ServeSurface, SurfaceError, RunSurface,
    seed_for_index,
)
from .sandbox import SandboxUnavailable, validate_sandbox
from .scoring import canonical_preparation_issues, compare_cell, overall_verdict, receipt_schema_errors
from .tasks import CANONICAL_FAMILIES, Task, generate_tasks
from .trust import (
    FreshSplitSpec, certification_block, certification_limits, cells_from_manifest,
    critical_grader_files, diagnostic_tree_sha256, fresh_split_from_manifest, generate_fresh_private_seed,
    policy_from_manifest, sampling_from_manifest, sha256_bytes, sha256_file, tree_sha256,
)


class EvaluationError(RuntimeError):
    """The evaluation could not be completed honestly."""


@dataclass(frozen=True)
class OfficialRun:
    """Typed official run derived from a verified manifest and trust anchor."""

    trust_info: dict[str, Any]
    manifest: dict[str, Any]
    baseline_bin: str
    candidate_bin: str
    model: str
    surface_name: str
    cells: tuple[CellSpec, ...]
    sampling: SamplingSpec
    policy: PolicySpec
    suite_seed: int
    task_count: int
    families: tuple[str, ...]
    quality_margin_tasks: int
    speedup_threshold_pct: float
    env_extra: dict[str, str]
    baseline_expected_sha: str
    checkpoint_expected_sha: str
    fresh_split: FreshSplitSpec | None = None
    fresh_seed: int | None = field(default=None, repr=False)
    work_dir: Path | None = None
    log_dir: Path | None = None
    argv: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.trust_info, dict) or not isinstance(self.manifest, dict):
            raise EvaluationError("OfficialRun requires a verified manifest and trust anchor")
        if self.manifest.get("official") is not True:
            raise EvaluationError("OfficialRun requires an official manifest")
        if self.manifest.get("kind") != KIND_MANIFEST:
            raise EvaluationError("OfficialRun requires a manifest trust payload")
        if self.fresh_split is not None:
            if self.fresh_seed is None:
                raise EvaluationError("fresh split requires a cryptographic fresh seed")
            if self.fresh_seed == self.suite_seed:
                raise EvaluationError("fresh split seed must differ from the calibration suite seed")

    @classmethod
    def from_trust(
        cls,
        trust_info: dict[str, Any],
        *,
        baseline_bin: str,
        candidate_bin: str,
        model: str,
        work_dir: Path | None = None,
        log_dir: Path | None = None,
        argv: list[str] | None = None,
    ) -> "OfficialRun":
        required = (
            "manifest", "anchor", "manifest_path", "manifest_sha256",
            "anchor_path", "anchor_sha256",
        )
        if not isinstance(trust_info, dict) or not all(key in trust_info for key in required):
            raise EvaluationError("OfficialRun requires trust info loaded by load_trust")
        manifest = trust_info.get("manifest")
        if not isinstance(manifest, dict) or manifest.get("kind") != KIND_MANIFEST:
            raise EvaluationError("OfficialRun requires a validated manifest trust payload")
        if manifest.get("official") is not True:
            raise EvaluationError("OfficialRun requires an official manifest")
        suite = manifest["suite"]
        suite_seed = int(suite["suite_seed"])
        fresh_split = fresh_split_from_manifest(manifest)
        fresh_seed = (
            generate_fresh_private_seed(exclude=(suite_seed,)) if fresh_split is not None else None
        )
        policy_raw = manifest["policy"]
        return cls(
            trust_info=trust_info,
            manifest=manifest,
            baseline_bin=baseline_bin,
            candidate_bin=candidate_bin,
            model=model,
            surface_name=str(manifest["surface"]),
            cells=tuple(cells_from_manifest(manifest)),
            sampling=sampling_from_manifest(manifest),
            policy=policy_from_manifest(manifest),
            suite_seed=suite_seed,
            task_count=int(suite["task_count"]),
            families=tuple(suite["families"]),
            quality_margin_tasks=int(policy_raw.get("quality_margin_tasks", 0)),
            speedup_threshold_pct=float(policy_raw.get("speedup_threshold_pct", 0.0)),
            env_extra=dict(manifest.get("env", {})),
            baseline_expected_sha=str(manifest["baseline"]["binary_sha256"]),
            checkpoint_expected_sha=str(manifest["model"]["checkpoint_sha256"]),
            fresh_split=fresh_split,
            fresh_seed=fresh_seed,
            work_dir=work_dir,
            log_dir=log_dir,
            argv=tuple(argv) if argv is not None else tuple(sys.argv),
        )


@dataclass(frozen=True)
class DiagnosticRun:
    """Typed diagnostic run; structurally unable to claim official status."""

    baseline_bin: str
    candidate_bin: str
    model: str
    surface_name: str
    cells: tuple[CellSpec, ...]
    sampling: SamplingSpec
    policy: PolicySpec
    suite_seed: int
    task_count: int
    families: tuple[str, ...]
    quality_margin_tasks: int
    speedup_threshold_pct: float
    env_extra: dict[str, str] = field(default_factory=dict)
    diagnostic_label: str | None = None
    work_dir: Path | None = None
    log_dir: Path | None = None
    argv: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.surface_name not in ("run", "serve"):
            raise EvaluationError(f"unknown surface: {self.surface_name}")
        if not self.cells:
            raise EvaluationError("diagnostic run requires at least one cell")
        if self.task_count < 1:
            raise EvaluationError("diagnostic run requires task_count >= 1")


@dataclass(frozen=True)
class ParityRun:
    """Read-only reader for legacy GPU parity evidence; never reward-eligible."""

    path: str
    evidence: dict[str, Any]
    evidence_sha256: str
    binary_sha256: str | None
    cli_parity: str | None
    status: str | None
    reward_eligible: bool = False

    def __post_init__(self) -> None:
        if self.reward_eligible:
            raise EvaluationError("legacy GPU parity evidence cannot be reward-eligible")

    @classmethod
    def from_path(cls, path: Path, *, expected_binary_sha256: str | None = None) -> "ParityRun":
        source = Path(path)
        try:
            raw = source.read_bytes()
        except OSError as exc:
            raise EvaluationError(f"cannot read parity evidence at {source}: {exc}") from exc
        try:
            obj = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            raise EvaluationError(f"parity evidence is not valid JSON: {exc}") from exc
        if not isinstance(obj, dict):
            raise EvaluationError("parity evidence must be a JSON object")
        if "kind" in obj:
            raise EvaluationError(
                "legacy GPU parity evidence must not declare a receipt kind; "
                "official/diagnostic/hillclimb receipts are not parity evidence"
            )
        if "verdict" in obj:
            raise EvaluationError("legacy GPU parity evidence must not carry a reward verdict")
        if "cells" in obj or "trust" in obj:
            raise EvaluationError("official/diagnostic receipts are not legacy GPU parity evidence")
        if obj.get("schema_version") != 1:
            raise EvaluationError("legacy GPU parity evidence schema_version must be 1")
        if not isinstance(obj.get("cuda_tests"), dict) or "cli_parity" not in obj:
            raise EvaluationError("legacy GPU parity evidence missing cuda_tests/cli_parity")
        binary_sha = obj.get("binary_sha256")
        if binary_sha is not None and not isinstance(binary_sha, str):
            raise EvaluationError("parity evidence binary_sha256 must be a string or null")
        if expected_binary_sha256 is not None and binary_sha != expected_binary_sha256:
            raise EvaluationError(
                f"parity evidence binary sha256 mismatch: expected {expected_binary_sha256}, "
                f"actual {binary_sha}"
            )
        return cls(
            path=str(source.resolve()),
            evidence=obj,
            evidence_sha256=sha256_bytes(raw),
            binary_sha256=binary_sha,
            cli_parity=obj.get("cli_parity"),
            status=obj.get("status"),
        )

    def summary(self) -> dict[str, Any]:
        return {
            "reward_eligible": False,
            "path": self.path,
            "evidence_sha256": self.evidence_sha256,
            "status": self.status,
            "cli_parity": self.cli_parity,
            "binary_sha256": self.binary_sha256,
            "note": "Legacy GPU parity evidence only; never an official paired evaluation result.",
        }


EVAL_ROOT = Path(__file__).resolve().parent.parent


def _host_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "hostname": socket.gethostname(),
    }
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            proc = subprocess.run(
                [nvidia_smi, "--query-gpu=name,memory.total", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=5,
            )
            info["gpu_advisory"] = [line.strip() for line in (proc.stdout or "").splitlines() if line.strip()]
            info["gpu_advisory_note"] = "advisory only; hardware is not attested"
        except (OSError, subprocess.TimeoutExpired) as exc:
            info["gpu_advisory_error"] = str(exc)
    else:
        info["gpu_advisory"] = None
    return info


def _binary_provenance(path: str, expected_sha: str | None = None) -> dict[str, Any]:
    binary = Path(path)
    if not binary.is_file():
        raise EvaluationError(f"binary does not exist or is not a file: {path}")
    if not os.access(binary, os.X_OK):
        raise EvaluationError(f"binary is not executable: {path}")
    actual_sha = sha256_file(binary)
    size = binary.stat().st_size
    record: dict[str, Any] = {
        "path": str(binary.resolve()),
        "sha256": actual_sha,
        "size_bytes": size,
        "version_probe": {"reported_version": None, "trusted": False, "note": "not executed outside isolation"},
    }
    if expected_sha is not None:
        if actual_sha != expected_sha:
            raise EvaluationError(f"baseline binary sha256 {actual_sha} does not match manifest {expected_sha}")
        record["expected_sha256"] = expected_sha
        record["matches_expected_sha256"] = actual_sha == expected_sha
    return record


def _task_public_list(tasks: list[Task], sampling: SamplingSpec) -> list[dict[str, Any]]:
    result = []
    for task in tasks:
        public = task.public_dict()
        public["generation_seed"] = public.pop("seed")
        public["request_seed"] = seed_for_index(sampling.seed_base, task.index)
        public["seed"] = public["request_seed"]
        result.append(public)
    return result


def _merge_episode(ep: Episode, oracle_result: dict[str, Any] | None, task: Task) -> dict[str, Any]:
    record = ep.receipt_dict()
    record["task_family"] = task.family
    if oracle_result is None:
        record["oracle"] = {
            "evaluated": False,
            "passed": False,
            "failed_check_count": None,
            "failed_checks": [],
            "reason": "no valid artifact",
        }
        record["resolved"] = False
    else:
        failed = oracle_result.get("failed_checks", [])
        record["oracle"] = {
            "evaluated": True,
            "passed": bool(oracle_result.get("passed")),
            "failed_check_count": len(failed),
            "failed_checks": [
                {"viewport": c.get("viewport"), "name": c.get("name"), "detail": c.get("detail")}
                for c in failed[:50]
            ],
        }
        record["resolved"] = bool(oracle_result.get("passed"))
    return record


def _write_logs(log_dir: Path, cell_name: str, variant: str, task: Task, phase: str,
                episode: Episode, oracle_result: dict[str, Any] | None) -> None:
    target = log_dir / "episodes" / cell_name / variant / task.id
    target.mkdir(parents=True, exist_ok=True)
    (target / "episode.json").write_text(
        json.dumps(episode.receipt_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    if oracle_result is not None:
        (target / "oracle.json").write_text(
            json.dumps(oracle_result, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    if episode.artifact:
        suffix = "txt" if task.text_case is not None else "html"
        artifact_dir = log_dir / "artifacts" / cell_name / variant / f"{task.id}.{suffix}"
        artifact_dir.parent.mkdir(parents=True, exist_ok=True)
        artifact_dir.write_text(episode.artifact, encoding="utf-8")


def _order_alternating_run(pair_orders: list[dict[str, Any]]) -> bool:
    if len(pair_orders) <= 1:
        return True
    orders = [tuple(rec["order"]) for rec in pair_orders]
    return all(orders[i] != orders[i - 1] for i in range(1, len(orders)))


def _order_alternating_serve(round_orders: list[dict[str, Any]]) -> bool:
    if len(round_orders) <= 1:
        return True
    orders = [tuple(rec["order"]) for rec in round_orders]
    return all(orders[i] != orders[i - 1] for i in range(1, len(orders)))


def _run_split(
    *,
    tasks: list[Task],
    task_public: list[dict[str, Any]],
    cells: list[CellSpec],
    baseline_bin: str,
    candidate_bin: str,
    model: str,
    surface_name: str,
    sampling: SamplingSpec,
    policy: PolicySpec,
    env_extra: dict[str, str],
    official: bool,
    root: Path,
    log_dir: Path | None,
    quality_margin_tasks: int,
    speedup_threshold_pct: float,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Run one task split across every cell; returns per-cell reports + qualification."""
    canonical = bool(tasks) and tasks[0].family in CANONICAL_FAMILIES
    serve_policy = replace(
        policy, server_startup_timeout_s=min(policy.server_startup_timeout_s, CANONICAL_STARTUP_CAP_S),
    ) if canonical else policy
    qualification_by_task: dict[str, dict[str, Any]] = {}
    cells_receipt: dict[str, Any] = {}
    for cell in cells:
        episodes_raw: dict[str, dict[str, Episode]] = {"baseline": {}, "candidate": {}}
        oracle_results: dict[tuple[str, str], dict[str, Any] | None] = {}
        pair_orders: list[dict[str, Any]] = []
        round_orders: list[dict[str, Any]] = []
        sessions_receipt: dict[str, list[dict[str, Any]]] = {"baseline": [], "candidate": []}

        def process_oracle(task: Task) -> None:
            artifacts = []
            for variant in ("baseline", "candidate"):
                ep = episodes_raw[variant].get(task.id)
                if ep is not None and ep.status == "ok" and ep.artifact:
                    artifacts.append({"label": variant, "html": ep.artifact})
            qualification, results = qualify_and_evaluate(task, artifacts)
            if not qualification.get("qualified"):
                raise EvaluationError(
                    f"oracle qualification failed for {task.id}: "
                    f"reference_passed={qualification['reference']['passed']} "
                    f"reference_checks={qualification['reference']['check_count']} "
                    f"null_failed={qualification['null_page']['failed_check_count']} "
                    f"null_empty={qualification['null_empty']}"
                )
            qualification_by_task[task.id] = qualification
            for variant in ("baseline", "candidate"):
                oracle_results[(task.id, variant)] = results.get(variant)

        if surface_name == "run":
            runners = {
                "baseline": RunSurface(baseline_bin, model, sampling, cell, policy, root, env_extra, official),
                "candidate": RunSurface(candidate_bin, model, sampling, cell, policy, root, env_extra, official),
            }
            for task in tasks:
                order = ["baseline", "candidate"] if task.index % 2 == 0 else ["candidate", "baseline"]
                seed = seed_for_index(sampling.seed_base, task.index)
                for variant in order:
                    ep = runners[variant].run_episode(variant, task, seed)
                    episodes_raw[variant][task.id] = ep
                pair_orders.append({"task_id": task.id, "order": order})
                process_oracle(task)
            sessions_receipt = {
                "baseline": [{"surface": "run", "one_shot": True, "episodes": len(tasks)}],
                "candidate": [{"surface": "run", "one_shot": True, "episodes": len(tasks)}],
            }
            alternating = _order_alternating_run(pair_orders)
        else:
            runners = {
                "baseline": ServeSurface(baseline_bin, model, sampling, cell, serve_policy, root, env_extra, official),
                "candidate": ServeSurface(candidate_bin, model, sampling, cell, serve_policy, root, env_extra, official),
            }
            if policy.serve_tasks_per_round:
                round_size = min(policy.serve_tasks_per_round, len(tasks))
            elif len(tasks) == 1:
                round_size = 1
            else:
                round_size = max(1, (len(tasks) + 1) // 2)
            rounds = [tasks[i:i + round_size] for i in range(0, len(tasks), round_size)]
            for round_index, round_tasks in enumerate(rounds):
                order = ["baseline", "candidate"] if round_index % 2 == 0 else ["candidate", "baseline"]
                round_orders.append({
                    "round": round_index,
                    "task_ids": [t.id for t in round_tasks],
                    "order": order,
                })
                for variant in order:
                    session_id = f"{cell.name}-round{round_index}-{variant}"
                    session_record: dict[str, Any] = {
                        "session_id": session_id,
                        "variant": variant,
                        "surface": "serve",
                        "round": round_index,
                        "task_ids": [t.id for t in round_tasks],
                        "startup_ms": None,
                        "error": None,
                        "stderr_bytes": None,
                        "stderr_excerpt": None,
                    }
                    handle = None
                    worker = runners[variant]
                    if canonical:
                        session_record["warmup"] = None
                    try:
                        handle = worker.start(session_id)
                        session_record["startup_ms"] = round(handle.startup_ms, 3)
                    except SurfaceError as exc:
                        session_record["error"] = {"category": exc.category, "message": exc.message}
                    try:
                        if handle is not None and canonical:
                            warmup = worker.warmup(handle, seed_for_index(sampling.seed_base, 0x80000000 + round_index))
                            session_record["warmup"] = warmup
                            if warmup["status"] != "ok":
                                session_record["error"] = warmup["error"]
                        if handle is not None and session_record["error"] is None:
                            for task in round_tasks:
                                seed = seed_for_index(sampling.seed_base, task.index)
                                if task.family == "pi_html":
                                    ep = worker.run_pi_episode(handle, variant, task, seed)
                                else:
                                    ep = worker.run_episode(handle, variant, task, seed)
                                ep.session_id = session_id
                                episodes_raw[variant][task.id] = ep
                        else:
                            err = session_record["error"] or {"category": "serve_start", "message": "unknown"}
                            for task in round_tasks:
                                episodes_raw[variant][task.id] = Episode(
                                    variant=variant, task_id=task.id,
                                    seed=seed_for_index(sampling.seed_base, task.index),
                                    status="error",
                                    error={"category": "serve_preparation", "message": err["message"]}
                                    if canonical else {"category": "serve_start", **err},
                                    session_id=session_id,
                                )
                    finally:
                        if handle is not None:
                            session_record["stderr_bytes"] = handle.stderr_total[0]
                            excerpt = handle.stderr_text()
                            session_record["stderr_excerpt"] = excerpt[-2000:] if excerpt else None
                            runners[variant].stop(handle)
                    sessions_receipt[variant].append(session_record)
                for task in round_tasks:
                    process_oracle(task)
            alternating = _order_alternating_serve(round_orders)

        baseline_eps: list[dict[str, Any]] = []
        candidate_eps: list[dict[str, Any]] = []
        for task in tasks:
            for variant, bucket in (("baseline", baseline_eps), ("candidate", candidate_eps)):
                ep = episodes_raw[variant][task.id]
                oracle_res = oracle_results.get((task.id, variant))
                merged = _merge_episode(ep, oracle_res, task)
                bucket.append(merged)
                if log_dir is not None:
                    _write_logs(Path(log_dir), cell.name, variant, task, surface_name, ep, oracle_res)
        pairing_issues: list[str] = []
        if canonical:
            pairing_issues.extend(canonical_preparation_issues(baseline_eps + candidate_eps))
        pairing_issues.extend(
            f"{ep['task_id']} failed runtime contract validation"
            for ep in baseline_eps + candidate_eps
            if (ep.get("error") or {}).get("category") == "contract_mismatch"
        )
        if not alternating and len(tasks) > 1:
            pairing_issues.append("task order did not alternate between variants")
        comparison = compare_cell(
            baseline_eps=baseline_eps,
            candidate_eps=candidate_eps,
            task_public=task_public,
            quality_margin_tasks=quality_margin_tasks,
            speedup_threshold_pct=speedup_threshold_pct,
            pairing_issues=pairing_issues,
        )
        cells_receipt[cell.name] = {
            "cell": {
                "name": cell.name,
                "profile": cell.profile,
                "ctx": cell.ctx,
                "effort": cell.effort,
                "kv_mode": cell.kv_mode,
            },
            "surface": surface_name,
            "episodes": {"baseline": baseline_eps, "candidate": candidate_eps},
            "sessions": sessions_receipt,
            "order": pair_orders if surface_name == "run" else round_orders,
            "alternating_order": alternating,
            "comparison": comparison,
        }
    split_comparisons = {name: data["comparison"] for name, data in cells_receipt.items()}
    qualification_list = [qualification_by_task[t.id] for t in tasks]
    split_all_qualified = bool(qualification_list) and all(
        q.get("qualified") for q in qualification_list
    )
    return cells_receipt, qualification_list, {
        "verdict": overall_verdict(split_comparisons),
        "all_qualified": split_all_qualified,
    }


def _execute(run: OfficialRun | DiagnosticRun) -> dict[str, Any]:
    official = isinstance(run, OfficialRun)
    if not isinstance(run, (OfficialRun, DiagnosticRun)):
        raise EvaluationError("evaluation requires an OfficialRun or DiagnosticRun")
    surface_name = run.surface_name
    if surface_name not in ("run", "serve"):
        raise EvaluationError(f"unknown surface: {surface_name}")
    try:
        suite_name = get_suite_name(run.families)
    except ValueError as exc:
        raise EvaluationError(str(exc)) from exc
    if any(family in CANONICAL_FAMILIES for family in run.families) and surface_name != "serve":
        raise EvaluationError("canonical workloads require the serve surface")

    try:
        calibration_tasks = generate_tasks(run.suite_seed, run.task_count, list(run.families))
    except ValueError as exc:
        raise EvaluationError(f"task generation failed: {exc}") from exc
    baseline_expected = run.baseline_expected_sha if official else None
    checkpoint_expected = run.checkpoint_expected_sha if official else None
    baseline_prov = _binary_provenance(run.baseline_bin, baseline_expected)
    candidate_prov = _binary_provenance(run.candidate_bin)
    baseline_bin, candidate_bin = baseline_prov["path"], candidate_prov["path"]
    model_path = Path(run.model).resolve()
    model = str(model_path)
    if not model_path.exists():
        raise EvaluationError(f"checkpoint path does not exist: {model}")
    if official:
        try:
            validate_sandbox(model, serve=surface_name == "serve")
        except SandboxUnavailable as exc:
            raise EvaluationError(str(exc)) from exc
    if official:
        checkpoint_sha, checkpoint_source = tree_sha256(model_path), "content"
    else:
        checkpoint_sha, checkpoint_source = diagnostic_tree_sha256(model_path)
    if checkpoint_expected is not None and checkpoint_sha != checkpoint_expected:
        raise EvaluationError(
            f"checkpoint sha256 mismatch: expected {checkpoint_expected}, actual {checkpoint_sha}"
        )

    env_extra = dict(run.env_extra)
    root = Path(tempfile.mkdtemp(prefix="inkwell-eval-", dir=str(run.work_dir) if run.work_dir else None))
    cells_receipt: dict[str, Any] = {}
    calibration_public = _task_public_list(calibration_tasks, run.sampling)
    all_qualification: list[dict[str, Any]] = []
    split_meta: dict[str, Any] = {}
    evaluated_cells: list[CellSpec] = []

    try:
        calibration_cells_receipt, calibration_qual, calibration_extra = _run_split(
            tasks=calibration_tasks,
            task_public=calibration_public,
            cells=list(run.cells),
            baseline_bin=baseline_bin,
            candidate_bin=candidate_bin,
            model=model,
            surface_name=surface_name,
            sampling=run.sampling,
            policy=run.policy,
            env_extra=env_extra,
            official=official,
            root=root,
            log_dir=run.log_dir,
            quality_margin_tasks=run.quality_margin_tasks,
            speedup_threshold_pct=run.speedup_threshold_pct,
        )
        cells_receipt.update(calibration_cells_receipt)
        all_qualification.extend(calibration_qual)
        evaluated_cells.extend(run.cells)
        split_meta["calibration"] = {
            "name": "calibration",
            "cell_names": list(calibration_cells_receipt.keys()),
            "verdict": calibration_extra["verdict"]["verdict"],
            "suite": {
                "name": suite_name,
                "suite_seed": run.suite_seed,
                "task_count": run.task_count,
                "families": list(run.families),
                "tasks": calibration_public,
            },
            "qualification": {
                "all_qualified": calibration_extra["all_qualified"],
                "tasks": calibration_qual,
            },
        }

        if official and run.fresh_split is not None:
            assert isinstance(run, OfficialRun)
            if run.fresh_seed is None:
                raise EvaluationError("fresh split requires a cryptographic fresh seed")
            fresh_seed = run.fresh_seed
            try:
                fresh_tasks = generate_tasks(
                    fresh_seed, run.fresh_split.task_count, list(run.fresh_split.families)
                )
            except ValueError as exc:
                raise EvaluationError(f"fresh split task generation failed: {exc}") from exc
            fresh_public = _task_public_list(fresh_tasks, run.sampling)
            fresh_cells = [
                CellSpec(
                    name=f"fresh:{cell.name}", profile=cell.profile, ctx=cell.ctx,
                    effort=cell.effort, kv_mode=cell.kv_mode,
                )
                for cell in run.cells
            ]
            if set(c.name for c in fresh_cells) & set(c.name for c in run.cells):
                raise EvaluationError("fresh split cell names collide with calibration cell names")
            fresh_cells_receipt, fresh_qual, fresh_extra = _run_split(
                tasks=fresh_tasks,
                task_public=fresh_public,
                cells=fresh_cells,
                baseline_bin=baseline_bin,
                candidate_bin=candidate_bin,
                model=model,
                surface_name=surface_name,
                sampling=run.sampling,
                policy=run.policy,
                env_extra=env_extra,
                official=True,
                root=root,
                log_dir=run.log_dir,
                quality_margin_tasks=run.quality_margin_tasks,
                speedup_threshold_pct=run.speedup_threshold_pct,
            )
            cells_receipt.update(fresh_cells_receipt)
            all_qualification.extend(fresh_qual)
            evaluated_cells.extend(fresh_cells)
            split_meta["fresh"] = {
                "name": "fresh",
                "seed_source": run.fresh_split.seed_source,
                "suite_seed": fresh_seed,
                "cell_names": list(fresh_cells_receipt.keys()),
                "verdict": fresh_extra["verdict"]["verdict"],
                "suite": {
                    "name": suite_name,
                    "suite_seed": fresh_seed,
                    "task_count": run.fresh_split.task_count,
                    "families": list(run.fresh_split.families),
                    "tasks": fresh_public,
                },
                "qualification": {
                    "all_qualified": fresh_extra["all_qualified"],
                    "tasks": fresh_qual,
                },
            }

        comparisons = {name: data["comparison"] for name, data in cells_receipt.items()}
        overall = overall_verdict(comparisons)
        if "fresh" in split_meta:
            split_accepts = [
                meta["verdict"].startswith("ACCEPT") for meta in split_meta.values()
            ]
            if overall["verdict"].startswith("ACCEPT") and not all(split_accepts):
                rejected_splits = [
                    f"{name}={meta['verdict']}"
                    for name, meta in split_meta.items()
                    if not meta["verdict"].startswith("ACCEPT")
                ]
                overall = {
                    "verdict": "REJECT (MULTI_CELL_FAILURE)",
                    "reasons": [
                        *overall.get("reasons", []),
                        "combined ACCEPT blocked; split rejections: " + ", ".join(rejected_splits),
                    ],
                    "cell_verdicts": overall.get("cell_verdicts", {}),
                }
        all_qualified = bool(all_qualification) and all(
            q.get("qualified") for q in all_qualification
        )
        if not all_qualified:
            raise EvaluationError("not all tasks passed oracle qualification")

        timestamp = datetime.now(timezone.utc).isoformat()
        provenance: dict[str, Any] = {
            "timestamp_utc": timestamp,
            "evaluator_version": EVALUATOR_VERSION,
            "evaluator_root": str(EVAL_ROOT),
            "evaluator_files": critical_grader_files(EVAL_ROOT),
            "argv": list(run.argv) if run.argv else list(sys.argv),
            "host": _host_info(),
            "baseline_binary": baseline_prov,
            "candidate_binary": candidate_prov,
            "checkpoint": {
                "path": str(model_path.resolve()),
                "sha256": checkpoint_sha,
                "sha256_source": checkpoint_source,
                "expected_sha256": checkpoint_expected,
                "matches_expected_sha256": None if checkpoint_expected is None else checkpoint_sha == checkpoint_expected,
            },
            "surface": surface_name,
            "cells": [
                {"name": c.name, "profile": c.profile, "ctx": c.ctx, "effort": c.effort, "kv_mode": c.kv_mode}
                for c in evaluated_cells
            ],
            "sampling": {
                "temperature": run.sampling.temperature,
                "top_p": run.sampling.top_p,
                "top_k": run.sampling.top_k,
                "min_p": run.sampling.min_p,
                "max_tokens": run.sampling.max_tokens,
                "seed_base": run.sampling.seed_base,
                "stop": list(run.sampling.stop),
            },
            "policy": {
                "timeout_s": run.policy.timeout_s,
                "max_output_bytes": run.policy.max_output_bytes,
                "server_startup_timeout_s": run.policy.server_startup_timeout_s,
                "serve_tasks_per_round": run.policy.serve_tasks_per_round,
            },
            "isolation": {
                "candidate_linux_namespaces": official,
                "server_unix_socket_transport": official and surface_name == "serve",
                "per_episode_or_session_home": True,
                "inherited_env_allowlist": [
                    "PATH", "LD_LIBRARY_PATH", "CUDA_HOME", "CUDA_VISIBLE_DEVICES",
                    "NVIDIA_VISIBLE_DEVICES", "LANG", "LC_ALL", "TZ",
                ],
                "inkwell_env_inherited": False,
                "manifest_env_keys": sorted(env_extra.keys()),
                "prompt_delivery": (
                    "isolated Pi workspace and HTTP chat turns" if run.families == ("pi_html",)
                    else "single prompt file in temporary cwd" if surface_name == "run"
                    else "HTTP chat request"
                ),
            },
        }
        base_receipt: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "kind": KIND_OFFICIAL if official else KIND_DIAGNOSTIC,
            "official": official,
            "evaluator_version": EVALUATOR_VERSION,
            "timestamp_utc": timestamp,
            "verdict": overall["verdict"],
            "overall": overall,
            "suite": {
                "name": suite_name,
                "suite_seed": run.suite_seed,
                "task_count": run.task_count,
                "families": list(run.families),
                "tasks": calibration_public,
            },
            "qualification": {
                "all_qualified": all_qualified,
                "tasks": all_qualification,
            },
            "provenance": provenance,
            "cells": cells_receipt,
            "artifacts_dir": str(Path(run.log_dir).resolve()) if run.log_dir is not None else None,
        }
        if "fresh" in split_meta:
            base_receipt["splits"] = {
                "calibration": split_meta["calibration"],
                "fresh": split_meta["fresh"],
            }
        if official:
            assert isinstance(run, OfficialRun)
            manifest = run.manifest
            trust_info = run.trust_info
            base_receipt["status"] = "pass" if overall["verdict"].startswith("ACCEPT") else "fail"
            base_receipt["manifest"] = manifest
            base_receipt["trust"] = {
                "manifest_path": trust_info["manifest_path"],
                "manifest_sha256": trust_info["manifest_sha256"],
                "anchor_path": trust_info["anchor_path"],
                "anchor_sha256": trust_info["anchor_sha256"],
                "grader_files_verified": True,
                "baseline_binary_sha256_expected": run.baseline_expected_sha,
                "baseline_binary_sha256_actual": baseline_prov["sha256"],
                "candidate_binary_sha256": candidate_prov["sha256"],
                "checkpoint_sha256_expected": run.checkpoint_expected_sha,
                "checkpoint_sha256_actual": checkpoint_sha,
            }
            base_receipt["certification"] = {
                **certification_block(trust_info, protocol_valid=True),
                "official": True,
                "scope": "Official protocol result under the supplied manifest and external trust anchor; "
                         "the limits below remain uncertified.",
            }
        else:
            assert isinstance(run, DiagnosticRun)
            base_receipt["status"] = "diagnostic"
            base_receipt["verdict"] = f"DIAGNOSTIC {overall['verdict']}"
            base_receipt["diagnostic_label"] = run.diagnostic_label
            base_receipt["certification"] = {
                "official": False,
                "note": "Diagnostic run only. Never cite as an official Inkwell result.",
                "reasons": [
                    "run through the diagnostic interface without a manifest and external trust anchor",
                    "overrides such as greedy temperature or custom tasks are permitted here only",
                ],
                "not_certified": certification_limits(),
            }
        schema_errors = receipt_schema_errors(base_receipt)
        if schema_errors:
            raise EvaluationError("internal receipt validation failed: " + "; ".join(schema_errors))
        return base_receipt
    finally:
        shutil.rmtree(root, ignore_errors=True)


def run_official(run: OfficialRun) -> dict[str, Any]:
    if not isinstance(run, OfficialRun):
        raise EvaluationError("run_official requires an OfficialRun")
    return _execute(run)


def run_diagnostic(run: DiagnosticRun) -> dict[str, Any]:
    if not isinstance(run, DiagnosticRun):
        raise EvaluationError("run_diagnostic requires a DiagnosticRun")
    return _execute(run)


def run_evaluation(run: OfficialRun | DiagnosticRun) -> dict[str, Any]:
    """Execute a typed run; legacy string modes are not accepted."""
    if isinstance(run, OfficialRun):
        return _execute(run)
    if isinstance(run, DiagnosticRun):
        return _execute(run)
    raise EvaluationError("run_evaluation requires an OfficialRun or DiagnosticRun")
