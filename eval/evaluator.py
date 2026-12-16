#!/usr/bin/env python3
"""External Inkwell evaluator CLI.

Subcommands:
  official    paired evaluation under an external manifest + trust anchor
  diagnostic  separate diagnostic evaluation (never an official result)
  qualify     generate tasks and prove reference passes / nulls fail
  replay      validate saved replay fixtures against the receipt contract
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

EVAL_ROOT = Path(__file__).resolve().parent
if str(EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(EVAL_ROOT))

from inkwell_eval import (  # noqa: E402
    EVALUATOR_VERSION, KIND_QUALIFICATION, SCHEMA_VERSION,
)
from inkwell_eval.oracle import OracleError, driver_sha256, qualify_task  # noqa: E402
from inkwell_eval.protocol import CellSpec, PolicySpec, SamplingSpec  # noqa: E402
from inkwell_eval.runner import (  # noqa: E402
    DiagnosticRun, EvaluationError, OfficialRun, run_evaluation,
)
from inkwell_eval.scoring import (  # noqa: E402
    ReceiptValidationError, receipt_schema_errors, validate_receipt, write_receipt_atomic,
)
from inkwell_eval.tasks import ALL_FAMILIES, CANONICAL_FAMILIES, generate_tasks  # noqa: E402
from inkwell_eval.trust import (  # noqa: E402
    TrustError, is_under, load_trust,
)


def _parse_families(text: str) -> list[str]:
    families = [part.strip() for part in text.split(",") if part.strip()]
    if not families:
        raise EvaluationError("families list is empty")
    for family in families:
        if family not in ALL_FAMILIES:
            raise EvaluationError(f"unknown family {family!r}; expected one of {list(ALL_FAMILIES)}")
    if len(set(families)) != len(families):
        raise EvaluationError("duplicate family in --families")
    return families


def _parse_env(pairs: list[str] | None) -> dict[str, str]:
    env: dict[str, str] = {}
    for item in pairs or []:
        if "=" not in item:
            raise EvaluationError(f"--env expects KEY=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        if not key or "\x00" in key or "\x00" in value:
            raise EvaluationError(f"invalid --env entry {item!r}")
        env[key] = value
    return env


def _finite(name: str, value: float) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
        raise EvaluationError(f"{name} must be finite")
    return float(value)


def _summary(receipt: dict[str, Any]) -> str:
    lines: list[str] = []
    if not receipt.get("official"):
        lines.append("DIAGNOSTIC ONLY - NOT AN OFFICIAL RESULT")
    lines.append(f"verdict: {receipt['verdict']}")
    for cell_name, cell_data in receipt.get("cells", {}).items():
        comp = cell_data["comparison"]
        metrics = comp["metrics"]
        b = metrics["baseline"]
        c = metrics["candidate"]
        lines.append(
            f"cell {cell_name}: baseline {b['resolved']}/{b['total_tasks']} resolved "
            f"(cost/solved={b['cost_per_solved_ms']} ms); candidate {c['resolved']}/{c['total_tasks']} "
            f"resolved (cost/solved={c['cost_per_solved_ms']} ms); "
            f"delta={metrics['cost_per_solved_delta_pct']}% -> {comp['verdict']}"
        )
        for reason in comp.get("reasons", []):
            lines.append(f"  reason: {reason}")
        lines.append(
            f"  timing: baseline sum={b['sum_latency_ms']} ms, candidate sum={c['sum_latency_ms']} ms"
        )
        focused = metrics.get("workload_timing")
        if focused is not None:
            lines.append(f"  workload timing (paired resolved episodes): {json.dumps(focused, sort_keys=True)}")
    qual = receipt.get("qualification", {})
    lines.append(
        f"oracle qualification: {'all tasks qualified' if qual.get('all_qualified') else 'NOT QUALIFIED'} "
        f"({len(qual.get('tasks', []))} tasks)"
    )
    prov = receipt.get("provenance", {})
    lines.append(
        f"surface={prov.get('surface')} baseline_sha256={prov.get('baseline_binary', {}).get('sha256')} "
        f"candidate_sha256={prov.get('candidate_binary', {}).get('sha256')}"
    )
    for split_name, split in receipt.get("splits", {}).items():
        lines.append(f"split {split_name}: {split['verdict']}")
    if receipt.get("official"):
        lines.append(f"manifest_sha256={receipt.get('trust', {}).get('manifest_sha256')}")
        lines.append(f"anchor_sha256={receipt.get('trust', {}).get('anchor_sha256')}")
    return "\n".join(lines)


def cmd_official(args: argparse.Namespace) -> int:
    candidate_root = Path(args.candidate_root).resolve() if args.candidate_root else EVAL_ROOT.parent
    trust_info = load_trust(Path(args.manifest), Path(args.trust_anchor), EVAL_ROOT, candidate_root)
    if args.candidate_root:
        for label, path in (
            ("trusted evaluator", EVAL_ROOT), ("baseline binary", args.baseline_bin),
            ("checkpoint", args.model), ("receipt", args.out), ("logs", args.log_dir),
        ):
            if path is not None and is_under(Path(path), candidate_root):
                raise TrustError(f"{label} must live outside the candidate root")

    baseline_path = Path(args.baseline_bin)
    if not baseline_path.is_file():
        raise TrustError(f"baseline binary does not exist: {baseline_path}")
    candidate_path = Path(args.candidate_bin)
    if not candidate_path.is_file():
        raise TrustError(f"candidate binary does not exist: {candidate_path}")

    model_path = Path(args.model)
    if not model_path.exists():
        raise TrustError(f"checkpoint path does not exist: {model_path}")

    run = OfficialRun.from_trust(
        trust_info,
        baseline_bin=str(baseline_path),
        candidate_bin=str(candidate_path),
        model=str(model_path),
        work_dir=Path(args.work_dir) if args.work_dir else None,
        log_dir=Path(args.log_dir) if args.log_dir else None,
        argv=list(sys.argv),
    )
    receipt = run_evaluation(run)
    validate_receipt(receipt)
    write_receipt_atomic(Path(args.out), receipt)
    print(_summary(receipt))
    print(f"receipt: {Path(args.out)}")
    return 0 if receipt["verdict"].startswith("ACCEPT") else 10


def cmd_diagnostic(args: argparse.Namespace) -> int:
    if args.task_count <= 0 or args.task_count > 64:
        raise EvaluationError("--task-count must be in 1..64")
    temperature = _finite("--temperature", args.temperature)
    if not (0.0 <= temperature <= 2.0):
        raise EvaluationError("--temperature must be in [0.0, 2.0]")
    top_p = _finite("--top-p", args.top_p)
    if not (0.0 < top_p <= 1.0):
        raise EvaluationError("--top-p must be in (0.0, 1.0]")
    min_p = _finite("--min-p", args.min_p)
    if not (0.0 <= min_p <= 1.0):
        raise EvaluationError("--min-p must be in [0.0, 1.0]")
    timeout = _finite("--timeout", args.timeout)
    if timeout <= 0:
        raise EvaluationError("--timeout must be positive")
    startup_timeout = _finite("--server-startup-timeout", args.server_startup_timeout)
    if startup_timeout <= 0:
        raise EvaluationError("--server-startup-timeout must be positive")
    if args.max_tokens < 1:
        raise EvaluationError("--max-tokens must be at least 1")
    if args.top_k < 1:
        raise EvaluationError("--top-k must be at least 1")
    if not (1024 <= args.max_output_bytes <= 16 * 1024 * 1024):
        raise EvaluationError("--max-output-bytes must be in 1024..16777216")
    if args.ctx < 1:
        raise EvaluationError("--ctx must be positive")
    if args.serve_tasks_per_round is not None and args.serve_tasks_per_round < 1:
        raise EvaluationError("--serve-tasks-per-round must be at least 1")
    families = _parse_families(args.families)
    env_extra = _parse_env(args.env)
    cell = CellSpec(
        name="diagnostic",
        profile=args.profile,
        ctx=args.ctx,
        effort=args.effort,
        kv_mode=args.kv_mode,
    )
    sampling = SamplingSpec(
        temperature=temperature,
        top_p=top_p,
        top_k=args.top_k,
        min_p=min_p,
        max_tokens=args.max_tokens,
        seed_base=args.seed_base,
    )
    policy = PolicySpec(
        timeout_s=timeout,
        max_output_bytes=args.max_output_bytes,
        server_startup_timeout_s=startup_timeout,
        serve_tasks_per_round=args.serve_tasks_per_round,
    )
    run = DiagnosticRun(
        baseline_bin=args.baseline_bin,
        candidate_bin=args.candidate_bin,
        model=args.model,
        surface_name=args.surface,
        cells=(cell,),
        sampling=sampling,
        policy=policy,
        suite_seed=args.suite_seed,
        task_count=args.task_count,
        families=tuple(families),
        quality_margin_tasks=args.quality_margin_tasks,
        speedup_threshold_pct=args.speedup_threshold_pct,
        env_extra=env_extra,
        diagnostic_label=args.label,
        work_dir=Path(args.work_dir) if args.work_dir else None,
        log_dir=Path(args.log_dir) if args.log_dir else None,
        argv=tuple(sys.argv),
    )
    receipt = run_evaluation(run)
    validate_receipt(receipt)
    write_receipt_atomic(Path(args.out), receipt)
    print(_summary(receipt))
    print(f"receipt: {Path(args.out)}")
    overall_verdict = receipt.get("overall", {}).get("verdict", "")
    return 0 if str(overall_verdict).startswith("ACCEPT") else 10


def cmd_qualify(args: argparse.Namespace) -> int:
    if args.task_count <= 0 or args.task_count > 64:
        raise EvaluationError("--task-count must be in 1..64")
    families = _parse_families(args.families)
    tasks = generate_tasks(args.suite_seed, args.task_count, families)
    results = []
    for task in tasks:
        results.append(qualify_task(task))
    all_ok = all(q.get("qualified") for q in results)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "kind": KIND_QUALIFICATION,
        "evaluator_version": EVALUATOR_VERSION,
        "suite_seed": args.suite_seed,
        "task_count": args.task_count,
        "families": families,
        "oracle_driver_sha256": driver_sha256(),
        "all_qualified": all_ok,
        "tasks": results,
    }
    if args.out:
        write_receipt_atomic(Path(args.out), payload)
    for result in results:
        print(
            f"{result['task_id']}: {'qualified' if result['qualified'] else 'FAILED'} "
            f"(reference checks={result['reference']['check_count']}, "
            f"reference failures={result['reference']['failed_check_count']}, "
            f"null page failures={result['null_page']['failed_check_count']}, "
            f"null empty={result['null_empty']['error']})"
        )
    print(f"all_qualified={all_ok}")
    return 0 if all_ok else 1


def cmd_replay(args: argparse.Namespace) -> int:
    fixtures_dir = Path(args.fixtures_dir) if args.fixtures_dir else EVAL_ROOT / "tests" / "replays"
    if not fixtures_dir.is_dir():
        raise EvaluationError(f"replay fixtures directory not found: {fixtures_dir}")
    files = sorted(fixtures_dir.glob("*.json"))
    if not files:
        raise EvaluationError(f"no replay fixtures found in {fixtures_dir}")
    failures = 0
    for path in files:
        try:
            fixture = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"FAIL {path.name}: unreadable fixture: {exc}")
            failures += 1
            continue
        name = fixture.get("name", path.stem)
        receipt = fixture.get("receipt")
        expect_valid = fixture.get("expect_valid")
        expected_contains = fixture.get("expected_error_contains", [])
        errors = receipt_schema_errors(receipt)
        actual_valid = len(errors) == 0
        fixture_ok = isinstance(expect_valid, bool) and actual_valid == expect_valid
        if not fixture_ok:
            print(
                f"FAIL {name}: expected valid={expect_valid} got valid={actual_valid} "
                f"errors={errors}"
            )
            failures += 1
            continue
        if expect_valid is False:
            joined = " | ".join(errors)
            missing = [needle for needle in expected_contains if needle not in joined]
            if missing:
                print(f"FAIL {name}: errors did not contain expected substrings {missing}; errors={joined}")
                failures += 1
                continue
        print(f"PASS {name}: valid={actual_valid}")
    print(f"replay fixtures: {len(files) - failures}/{len(files)} passed")
    return 0 if failures == 0 else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="External Inkwell paired evaluator")
    sub = parser.add_subparsers(dest="command", required=True)

    official = sub.add_parser("official", help="official paired evaluation under manifest + trust anchor")
    official.add_argument("--manifest", required=True)
    official.add_argument("--trust-anchor", required=True)
    official.add_argument("--baseline-bin", required=True)
    official.add_argument("--candidate-bin", required=True)
    official.add_argument("--model", required=True)
    official.add_argument("--out", required=True)
    official.add_argument("--log-dir")
    official.add_argument("--candidate-root", default=None)
    official.add_argument("--work-dir")
    official.set_defaults(func=cmd_official)

    diagnostic = sub.add_parser("diagnostic", help="separate diagnostic evaluation (not official)")
    diagnostic.add_argument("--baseline-bin", required=True)
    diagnostic.add_argument("--candidate-bin", required=True)
    diagnostic.add_argument("--model", required=True)
    diagnostic.add_argument("--out", required=True)
    diagnostic.add_argument("--surface", choices=("run", "serve"), default="serve")
    diagnostic.add_argument("--suite-seed", type=int, default=1)
    diagnostic.add_argument("--task-count", type=int, default=3)
    diagnostic.add_argument("--families", default="pi_html")
    diagnostic.add_argument("--temperature", type=float, default=0.7)
    diagnostic.add_argument("--top-p", type=float, default=0.95)
    diagnostic.add_argument("--top-k", type=int, default=40)
    diagnostic.add_argument("--min-p", type=float, default=0.05)
    diagnostic.add_argument("--max-tokens", type=int, default=1024)
    diagnostic.add_argument("--seed-base", type=int, default=42)
    diagnostic.add_argument("--ctx", type=int, default=4096)
    diagnostic.add_argument("--effort", default="none")
    diagnostic.add_argument("--profile", choices=("desktop", "dedicated"), default="dedicated")
    diagnostic.add_argument("--kv-mode", choices=("nvfp4_ram", "fp16_vram"), default=None)
    diagnostic.add_argument("--timeout", type=float, default=120.0)
    diagnostic.add_argument("--max-output-bytes", type=int, default=262144)
    diagnostic.add_argument("--server-startup-timeout", type=float, default=240.0)
    diagnostic.add_argument("--serve-tasks-per-round", type=int, default=None)
    diagnostic.add_argument("--quality-margin-tasks", type=int, default=0)
    diagnostic.add_argument("--speedup-threshold-pct", type=float, default=0.0)
    diagnostic.add_argument("--env", action="append", default=[])
    diagnostic.add_argument("--label", default=None)
    diagnostic.add_argument("--log-dir")
    diagnostic.add_argument("--work-dir")
    diagnostic.set_defaults(func=cmd_diagnostic)

    qualify = sub.add_parser("qualify", help="qualify generated tasks: reference passes, nulls fail")
    qualify.add_argument("--suite-seed", type=int, default=1)
    qualify.add_argument("--task-count", type=int, default=3)
    qualify.add_argument("--families", default=",".join(CANONICAL_FAMILIES))
    qualify.add_argument("--out", default=None)
    qualify.set_defaults(func=cmd_qualify)

    replay = sub.add_parser("replay", help="validate saved replay fixtures against receipt schema")
    replay.add_argument("--fixtures-dir", default=None)
    replay.set_defaults(func=cmd_replay)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (TrustError, EvaluationError, OracleError, ReceiptValidationError, ValueError, OSError) as exc:
        print(f"eval: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
