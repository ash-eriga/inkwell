"""End-to-end paired evaluator tests (diagnostic and official)."""

from __future__ import annotations

import contextlib
import io
import json
import shutil
import time
import unittest
from unittest import mock

from evaluator_fixtures import (
    broken_map, make_isolated_fixture, make_manifest, make_model, make_wrapper, reference_map, run_cli,
    temp_dir, write_manifest_and_anchor, write_map,
)
from inkwell_eval.scoring import (
    ReceiptValidationError, compare_cell, overall_verdict, receipt_schema_errors, validate_receipt,
)
from inkwell_eval.tasks import generate_tasks


class ScoringUnitTests(unittest.TestCase):
    def _task(self, index):
        return {
            "id": f"task-{index}",
            "request_seed": 100 + index,
        }

    def _episode(self, task_id, resolved, elapsed, seed, error=None):
        return {
            "task_id": task_id,
            "resolved": resolved,
            "elapsed_ms": elapsed,
            "seed": seed,
            "error": error,
            "ttft_visible_ms": elapsed / 2,
            "finish_reason": "stop",
        }

    def test_contract_mismatch_rejected(self):
        tasks = [self._task(0), self._task(1)]
        base = [self._episode("task-0", True, 100, 100), self._episode("task-1", True, 100, 101)]
        cand = [self._episode("task-0", True, 50, 999), self._episode("task-1", True, 50, 101)]
        comp = compare_cell(
            baseline_eps=base, candidate_eps=cand, task_public=tasks,
            quality_margin_tasks=0, speedup_threshold_pct=0.0,
        )
        self.assertEqual(comp["verdict"], "REJECT (CONTRACT_MISMATCH)")
        self.assertFalse(comp["contract_match"])
        self.assertTrue(any("seed mismatch" in reason for reason in comp["reasons"]))

    def test_serial_metric_includes_failures_and_timeouts(self):
        tasks = [self._task(0), self._task(1)]
        base = [
            self._episode("task-0", True, 100, 100),
            self._episode("task-1", False, 500, 101, {"category": "timeout"}),
        ]
        cand = [
            self._episode("task-0", True, 50, 100),
            self._episode("task-1", False, 50, 101, {"category": "timeout"}),
        ]
        comp = compare_cell(
            baseline_eps=base, candidate_eps=cand, task_public=tasks,
            quality_margin_tasks=0, speedup_threshold_pct=0.0,
        )
        metrics = comp["metrics"]
        self.assertEqual(metrics["baseline"]["resolved"], 1)
        self.assertEqual(metrics["baseline"]["sum_latency_ms"], 600.0)
        self.assertEqual(metrics["baseline"]["cost_per_solved_ms"], 600.0)
        self.assertEqual(metrics["candidate"]["sum_latency_ms"], 100.0)
        self.assertEqual(metrics["candidate"]["cost_per_solved_ms"], 100.0)
        self.assertEqual(metrics["cost_per_solved_delta_pct"], -83.3333)
        self.assertEqual(comp["verdict"], "ACCEPT (SPEEDUP)")

    def test_zero_resolutions_undefined_and_never_accepted(self):
        tasks = [self._task(0)]
        base = [self._episode("task-0", True, 100, 100)]
        cand = [self._episode("task-0", False, 10, 100, {"category": "empty_response"})]
        comp = compare_cell(
            baseline_eps=base, candidate_eps=cand, task_public=tasks,
            quality_margin_tasks=0, speedup_threshold_pct=0.0,
        )
        self.assertEqual(comp["verdict"], "REJECT (NO_SOLUTIONS)")
        self.assertIsNone(comp["metrics"]["candidate"]["cost_per_solved_ms"])
        self.assertEqual(comp["metrics"]["candidate"]["cost_undefined_reason"], "zero resolutions")
        self.assertFalse(comp["verdict"].startswith("ACCEPT"))

    def test_skipping_an_unsolved_task_is_not_a_speedup(self):
        tasks = [self._task(0), self._task(1)]
        base = [self._episode("task-0", True, 100, 100), self._episode("task-1", False, 500, 101)]
        cand = [self._episode("task-0", True, 100, 100), self._episode("task-1", False, 5, 101)]
        comp = compare_cell(
            baseline_eps=base, candidate_eps=cand, task_public=tasks,
            quality_margin_tasks=0, speedup_threshold_pct=0.0,
        )
        self.assertEqual(comp["verdict"], "ACCEPT (NEUTRAL)")
        self.assertAlmostEqual(comp["metrics"]["decision_cost_delta_pct"], 0.0)

    def test_quality_drop_rejected_even_when_much_faster(self):
        tasks = [self._task(0), self._task(1)]
        base = [self._episode("task-0", True, 500, 100), self._episode("task-1", True, 500, 101)]
        cand = [self._episode("task-0", True, 10, 100), self._episode("task-1", False, 10, 101)]
        comp = compare_cell(
            baseline_eps=base, candidate_eps=cand, task_public=tasks,
            quality_margin_tasks=0, speedup_threshold_pct=0.0,
        )
        self.assertEqual(comp["verdict"], "REJECT (QUALITY_DROP)")
        self.assertEqual(comp["metrics"]["quality_regression_tasks"], ["task-1"])
        # A permitted regression does not earn credit for abandoning the task.
        comp_margin = compare_cell(
            baseline_eps=base, candidate_eps=cand, task_public=tasks,
            quality_margin_tasks=1, speedup_threshold_pct=0.0,
        )
        self.assertEqual(comp_margin["verdict"], "REJECT (REGRESSION)")

    def test_regression_threshold_and_overall_multicell(self):
        tasks = [self._task(0)]
        base = [self._episode("task-0", True, 100, 100)]
        cand = [self._episode("task-0", True, 120, 100)]
        comp = compare_cell(
            baseline_eps=base, candidate_eps=cand, task_public=tasks,
            quality_margin_tasks=0, speedup_threshold_pct=5.0,
        )
        self.assertEqual(comp["verdict"], "REJECT (REGRESSION)")
        # Multi-cell: no cherry-picking a fast cell over a regressed one.
        good = dict(comp, verdict="ACCEPT (SPEEDUP)", reasons=["ok"])
        bad = comp
        overall = overall_verdict({"a": good, "b": bad})
        self.assertTrue(overall["verdict"].startswith("REJECT"))
        overall2 = overall_verdict({"a": good, "b": dict(good, verdict="ACCEPT (NEUTRAL)")})
        self.assertEqual(overall2["verdict"], "ACCEPT (NEUTRAL)")


class EvaluatorEndToEndTests(unittest.TestCase):
    def setUp(self):
        self.tmp = temp_dir("inkwell-e2e-")
        self.model = make_model(self.tmp)
        self.logs = self.tmp / "logs"
        self.out = self.tmp / "receipt.json"

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _tasks(self, seed, count, families):
        return generate_tasks(seed, count, list(families))

    def _wrap(self, name, tasks, env=None, map_override=None):
        mapping = map_override if map_override is not None else reference_map(tasks)
        return make_isolated_fixture(self.tmp, name, env or {}, mapping)

    def _decode_fixture(self, name, task, env):
        return self._wrap(
            name, [task], env,
            map_override={task.prompt_sha256(): task.text_case.reference},
        )

    def _decode_manifest(self, seed, baseline):
        return make_manifest(
            self.model, baseline, surface="serve",
            suite={"name": "decode-turn-v1", "suite_seed": seed, "task_count": 1,
                   "families": ["decode"]},
        )

    def _session_requests(self, session):
        markers = [
            line for line in (session.get("stderr_excerpt") or "").splitlines()
            if line.startswith("FAKE_REQUESTS ")
        ]
        self.assertTrue(markers, session.get("stderr_excerpt"))
        return json.loads(markers[-1][len("FAKE_REQUESTS "):])

    def test_official_canonical_warmup_once_before_task_and_excluded_from_timing(self):
        from inkwell_eval.protocol import seed_for_index

        seed = 5151
        task, = self._tasks(seed, 1, ["decode"])
        base = self._decode_fixture("warm-base", task, {
            "FAKE_WARMUP_DELAY_MS": "250", "FAKE_DELAY_MS": "40", "FAKE_CHUNK_DELAY_MS": "8",
        })
        cand = self._decode_fixture("warm-cand", task, {
            "FAKE_WARMUP_DELAY_MS": "250", "FAKE_DELAY_MS": "0",
            "FAKE_WARMUP_STATS_OVERRIDES": '{"cached_prompt_tokens": 0}',
            "FAKE_STATS_OVERRIDES": '{"cached_prompt_tokens": 0}',
        })
        manifest = self._decode_manifest(seed, base)
        manifest_path, anchor_path = write_manifest_and_anchor(self.tmp, manifest)
        proc = run_cli([
            "official", "--manifest", str(manifest_path), "--trust-anchor", str(anchor_path),
            "--baseline-bin", str(base), "--candidate-bin", str(cand),
            "--model", str(self.model), "--out", str(self.out),
        ])
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        receipt = validate_receipt(json.loads(self.out.read_text(encoding="utf-8")))
        self.assertEqual(receipt["verdict"], "ACCEPT (SPEEDUP)")

        expected_warmup_seed = seed_for_index(42, 0x80000000)
        task_sha = task.prompt_sha256()[:16]
        for variant in ("baseline", "candidate"):
            with self.subTest(variant=variant):
                sessions = receipt["cells"]["dedicated"]["sessions"][variant]
                self.assertEqual(len(sessions), 1)
                session = sessions[0]
                self.assertIsNone(session["error"])
                requests = self._session_requests(session)
                self.assertEqual(len(requests), 2, requests)
                warmup, measured = requests
                self.assertTrue(warmup["w"])
                self.assertEqual(warmup["cap"], 12)
                self.assertTrue(warmup["stream"])
                self.assertTrue(warmup["usage"])
                self.assertEqual(warmup["seed"], expected_warmup_seed)
                self.assertTrue(warmup["head"].startswith("Warmup request"))
                self.assertNotEqual(warmup["sha"], task_sha)
                self.assertFalse(measured["w"])
                self.assertEqual(measured["cap"], 1024)
                self.assertEqual(measured["sha"], task_sha)
                self.assertEqual(measured["seed"], seed_for_index(42, task.index))
                self.assertEqual(sum(1 for row in requests if row["w"]), 1)

                evidence = session["warmup"]
                self.assertEqual(
                    set(evidence), {"elapsed_ms", "status", "timeout_s", "error"})
                self.assertEqual(evidence["status"], "ok")
                self.assertIsNone(evidence["error"])
                self.assertEqual(evidence["timeout_s"], 60.0)
                self.assertGreaterEqual(evidence["elapsed_ms"], 200.0)
                self.assertLess(session["startup_ms"], evidence["elapsed_ms"])

                episode = receipt["cells"]["dedicated"]["episodes"][variant][0]
                self.assertEqual(episode["status"], "ok", episode["error"])
                self.assertTrue(episode["resolved"])
                self.assertNotIn("warmup", episode)
                self.assertLess(episode["elapsed_ms"], 200.0)
                self.assertLess(episode["elapsed_ms"], evidence["elapsed_ms"])
                metrics = receipt["cells"]["dedicated"]["comparison"]["metrics"][variant]
                self.assertLess(metrics["sum_latency_ms"], 200.0)
        baseline_ep = receipt["cells"]["dedicated"]["episodes"]["baseline"][0]
        self.assertGreaterEqual(baseline_ep["elapsed_ms"], 30.0)

    def test_official_canonical_warmup_failure_rejects_without_measured_requests(self):
        seed = 5252
        task, = self._tasks(seed, 1, ["decode"])
        base = self._decode_fixture("fail-base", task, {})
        manifest = self._decode_manifest(seed, base)
        manifest_path, anchor_path = write_manifest_and_anchor(self.tmp, manifest)
        cases = [
            ("http_500", {"FAKE_WARMUP_ERROR": "http_500"}, "http_error"),
            ("stats_mismatch", {"FAKE_WARMUP_ERROR": "stats_mismatch"}, "contract_mismatch"),
            (
                "cached_warmup",
                {"FAKE_WARMUP_STATS_OVERRIDES":
                 '{"prefilled_tokens": 0, "cached_prompt_tokens": 1}'},
                "contract_mismatch",
            ),
            (
                "legacy_partial_warmup",
                {"FAKE_WARMUP_STATS_OVERRIDES": '{"prefilled_tokens": 0}'},
                "contract_mismatch",
            ),
        ]
        for index, (mode, env, category) in enumerate(cases):
            with self.subTest(mode=mode):
                candidate = self._decode_fixture(
                    f"warm-fail-{index}", task, env,
                )
                out = self.tmp / f"warm-fail-{index}.json"
                proc = run_cli([
                    "official", "--manifest", str(manifest_path), "--trust-anchor", str(anchor_path),
                    "--baseline-bin", str(base), "--candidate-bin", str(candidate),
                    "--model", str(self.model), "--out", str(out),
                ])
                self.assertEqual(proc.returncode, 10, proc.stderr + proc.stdout)
                receipt = validate_receipt(json.loads(out.read_text(encoding="utf-8")))
                self.assertEqual(receipt["status"], "fail")
                self.assertTrue(receipt["verdict"].startswith("REJECT"))
                sessions = receipt["cells"]["dedicated"]["sessions"]
                self.assertEqual(sessions["baseline"][0]["warmup"]["status"], "ok")
                self.assertEqual(
                    len(self._session_requests(sessions["baseline"][0])), 2)
                failed = sessions["candidate"][0]
                self.assertEqual(failed["warmup"]["status"], "error")
                self.assertEqual(failed["warmup"]["error"]["category"], category)
                self.assertEqual(failed["error"]["category"], category)
                rows = receipt["cells"]["dedicated"]["episodes"]["candidate"]
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["status"], "error")
                self.assertEqual(rows[0]["error"]["category"], "serve_preparation")
                self.assertFalse(rows[0]["resolved"])
                baseline_row = receipt["cells"]["dedicated"]["episodes"]["baseline"][0]
                self.assertTrue(baseline_row["resolved"])
                requests = self._session_requests(failed)
                self.assertEqual(len(requests), 1, requests)
                self.assertTrue(requests[0]["w"])
                self.assertEqual(requests[0]["cap"], 12)
                self.assertEqual(requests[0]["err"], env.get("FAKE_WARMUP_ERROR"))

    def test_official_canonical_warmup_timeout_uses_bounded_deadline(self):
        import evaluator
        from inkwell_eval import protocol

        seed = 5353
        task, = self._tasks(seed, 1, ["decode"])
        base = self._decode_fixture("timeout-base", task, {})
        candidate = self._decode_fixture(
            "timeout-cand", task, {"FAKE_WARMUP_DELAY_MS": "5000"})
        manifest = self._decode_manifest(seed, base)
        manifest_path, anchor_path = write_manifest_and_anchor(self.tmp, manifest)
        out = self.tmp / "warm-timeout.json"
        started = time.monotonic()
        with mock.patch.object(protocol, "WARMUP_TIMEOUT_S", 0.2):
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rc = evaluator.main([
                    "official", "--manifest", str(manifest_path),
                    "--trust-anchor", str(anchor_path),
                    "--baseline-bin", str(base), "--candidate-bin", str(candidate),
                    "--model", str(self.model), "--out", str(out),
                ])
        elapsed = time.monotonic() - started
        self.assertEqual(rc, 10)
        self.assertLess(elapsed, 10.0)
        receipt = validate_receipt(json.loads(out.read_text(encoding="utf-8")))
        failed = receipt["cells"]["dedicated"]["sessions"]["candidate"][0]
        evidence = failed["warmup"]
        self.assertEqual(evidence["status"], "error")
        self.assertEqual(evidence["error"]["category"], "timeout")
        self.assertEqual(evidence["timeout_s"], 0.2)
        self.assertLess(evidence["elapsed_ms"], 1000.0)
        self.assertEqual(failed["error"]["category"], "timeout")
        self.assertEqual(receipt["cells"]["dedicated"]["sessions"]["baseline"][0]["warmup"]["status"], "ok")
        row = receipt["cells"]["dedicated"]["episodes"]["candidate"][0]
        self.assertEqual(row["error"]["category"], "serve_preparation")
        self.assertFalse(row["resolved"])

    def test_diagnostic_serve_speedup_alternating_order_and_logs(self):
        tasks = self._tasks(777, 2, ["filter_state", "form_validation"])
        base = self._wrap("base", tasks, {"FAKE_DELAY_MS": "90", "FAKE_STREAM_CHUNK_SIZE": "64"})
        cand = self._wrap("cand", tasks, {"FAKE_DELAY_MS": "0", "FAKE_STREAM_CHUNK_SIZE": "512"})
        proc = run_cli([
            "diagnostic", "--baseline-bin", str(base), "--candidate-bin", str(cand),
            "--model", str(self.model), "--surface", "serve", "--task-count", "2",
            "--suite-seed", "777", "--families", "filter_state,form_validation",
            "--max-tokens", "1024", "--timeout", "30", "--out", str(self.out),
            "--log-dir", str(self.logs), "--label", "unit-test",
        ])
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertIn("DIAGNOSTIC ONLY - NOT AN OFFICIAL RESULT", proc.stdout)
        receipt = json.loads(self.out.read_text(encoding="utf-8"))
        validate_receipt(receipt)
        self.assertEqual(receipt["kind"], "inkwell-eval-diagnostic")
        self.assertFalse(receipt["official"])
        self.assertEqual(receipt["status"], "diagnostic")
        self.assertTrue(receipt["verdict"].startswith("DIAGNOSTIC ACCEPT"))
        self.assertEqual(receipt["diagnostic_label"], "unit-test")
        self.assertTrue(receipt["qualification"]["all_qualified"])
        cell = receipt["cells"]["diagnostic"]
        self.assertEqual(cell["surface"], "serve")
        self.assertTrue(cell["alternating_order"])
        self.assertEqual(len(cell["order"]), 2)
        self.assertEqual(cell["order"][0]["order"], ["baseline", "candidate"])
        self.assertEqual(cell["order"][1]["order"], ["candidate", "baseline"])
        comp = cell["comparison"]
        self.assertEqual(comp["verdict"], "ACCEPT (SPEEDUP)")
        metrics = comp["metrics"]
        self.assertEqual(metrics["baseline"]["resolved"], 2)
        self.assertEqual(metrics["candidate"]["resolved"], 2)
        self.assertLess(metrics["candidate"]["cost_per_solved_ms"], metrics["baseline"]["cost_per_solved_ms"] * 0.5)
        # External time includes the injected 90ms delay; startup is separate.
        for ep in cell["episodes"]["baseline"]:
            self.assertEqual(ep["status"], "ok")
            self.assertTrue(ep["resolved"])
            self.assertGreaterEqual(ep["elapsed_ms"], 80.0)
            self.assertEqual(ep["oracle"]["failed_check_count"], 0)
        for session in cell["sessions"]["baseline"]:
            self.assertIsNotNone(session["startup_ms"])
        # Artifacts and diagnostics are written under the log directory.
        for task in tasks:
            artifact = self.logs / "artifacts" / "diagnostic" / "baseline" / f"{task.id}.html"
            self.assertTrue(artifact.is_file(), artifact)
            self.assertIn("<!DOCTYPE html>", artifact.read_text(encoding="utf-8"))
            self.assertTrue((self.logs / "episodes" / "diagnostic" / "baseline" / task.id / "oracle.json").is_file())

    def test_diagnostic_quality_drop_rejected_despite_speed(self):
        tasks = self._tasks(888, 2, ["filter_state", "form_validation"])
        base = self._wrap("base", tasks, {"FAKE_DELAY_MS": "80"})
        # Candidate is fast but only fixes task index 0; task index 1 stays broken.
        partial = reference_map([tasks[0]])
        partial.update(broken_map([tasks[1]]))
        cand = self._wrap("cand", tasks, {"FAKE_DELAY_MS": "0"}, map_override=partial)
        proc = run_cli([
            "diagnostic", "--baseline-bin", str(base), "--candidate-bin", str(cand),
            "--model", str(self.model), "--surface", "run", "--task-count", "2",
            "--suite-seed", "888", "--families", "filter_state,form_validation",
            "--out", str(self.out), "--timeout", "30",
        ])
        self.assertEqual(proc.returncode, 10, proc.stderr + proc.stdout)
        receipt = json.loads(self.out.read_text(encoding="utf-8"))
        validate_receipt(receipt)
        comp = receipt["cells"]["diagnostic"]["comparison"]
        self.assertEqual(comp["verdict"], "REJECT (QUALITY_DROP)")
        self.assertEqual(comp["metrics"]["baseline"]["resolved"], 2)
        self.assertEqual(comp["metrics"]["candidate"]["resolved"], 1)
        self.assertEqual(comp["metrics"]["quality_regression_tasks"], [tasks[1].id])
        self.assertTrue(receipt["verdict"].startswith("DIAGNOSTIC REJECT"))
        # Run surface alternates order too.
        order = receipt["cells"]["diagnostic"]["order"]
        self.assertEqual(order[0]["order"], ["baseline", "candidate"])
        self.assertEqual(order[1]["order"], ["candidate", "baseline"])

    def test_diagnostic_artifact_errors_and_timeout_accounting(self):
        tasks = self._tasks(999, 1, ["accordion_nav"])
        base = self._wrap("base", tasks, {"FAKE_DELAY_MS": "0"})
        null_map = write_map(self.tmp / "null-map.json", {})
        cand = make_wrapper(self.tmp, "cand-null", {
            "FAKE_MAP_FILE": str(null_map), "FAKE_MODE": "null",
        })
        proc = run_cli([
            "diagnostic", "--baseline-bin", str(base), "--candidate-bin", str(cand),
            "--model", str(self.model), "--surface", "run", "--task-count", "1",
            "--suite-seed", "999", "--families", "accordion_nav",
            "--out", str(self.out), "--timeout", "30",
        ])
        self.assertEqual(proc.returncode, 10, proc.stderr + proc.stdout)
        receipt = json.loads(self.out.read_text(encoding="utf-8"))
        validate_receipt(receipt)
        comp = receipt["cells"]["diagnostic"]["comparison"]
        self.assertEqual(comp["verdict"], "REJECT (NO_SOLUTIONS)")
        self.assertEqual(comp["metrics"]["candidate"]["resolved"], 0)
        self.assertIsNone(comp["metrics"]["candidate"]["cost_per_solved_ms"])
        self.assertEqual(comp["metrics"]["candidate"]["errors_by_category"], {"empty_response": 1})
        self.assertEqual(comp["metrics"]["baseline"]["resolved"], 1)

        # Leave room for interpreter startup under load without letting the slow candidate finish.
        slow = self._wrap("slow", tasks, {"FAKE_DELAY_MS": "3000"})
        out_timeout = self.tmp / "timeout.json"
        proc2 = run_cli([
            "diagnostic", "--baseline-bin", str(base), "--candidate-bin", str(slow),
            "--model", str(self.model), "--surface", "run", "--task-count", "1",
            "--suite-seed", "999", "--families", "accordion_nav",
            "--out", str(out_timeout), "--timeout", "1.0",
        ])
        self.assertEqual(proc2.returncode, 10, proc2.stderr + proc2.stdout)
        receipt2 = json.loads(out_timeout.read_text(encoding="utf-8"))
        validate_receipt(receipt2)
        comp2 = receipt2["cells"]["diagnostic"]["comparison"]
        self.assertEqual(comp2["verdict"], "REJECT (NO_SOLUTIONS)")
        self.assertEqual(comp2["metrics"]["candidate"]["errors_by_category"], {"timeout": 1})
        cand_ep = receipt2["cells"]["diagnostic"]["episodes"]["candidate"][0]
        self.assertEqual(cand_ep["error"]["category"], "timeout")
        self.assertGreaterEqual(cand_ep["elapsed_ms"], 900.0)

    def test_diagnostic_allows_greedy_temperature_but_labels_it(self):
        tasks = self._tasks(1001, 1, ["filter_state"])
        base = self._wrap("base", tasks)
        cand = self._wrap("cand", tasks)
        proc = run_cli([
            "diagnostic", "--baseline-bin", str(base), "--candidate-bin", str(cand),
            "--model", str(self.model), "--surface", "run", "--task-count", "1",
            "--suite-seed", "1001", "--families", "filter_state",
            "--temperature", "0", "--out", str(self.out), "--timeout", "30",
        ])
        self.assertIn(proc.returncode, (0, 10), proc.stderr + proc.stdout)
        receipt = json.loads(self.out.read_text(encoding="utf-8"))
        validate_receipt(receipt)
        self.assertFalse(receipt["official"])
        self.assertEqual(receipt["provenance"]["sampling"]["temperature"], 0.0)
        self.assertTrue(receipt["verdict"].startswith("DIAGNOSTIC"))
        self.assertFalse(receipt["certification"]["official"])

    def test_official_accept_and_quality_reject_receipts(self):
        tasks = self._tasks(2026, 1, ["filter_state"])
        base = self._wrap("base", tasks, {"FAKE_DELAY_MS": "70"})
        cand = self._wrap("cand", tasks, {"FAKE_DELAY_MS": "0"})
        manifest = make_manifest(
            self.model, base,
            manifest_id="official-e2e",
            suite={"name": "html-edit-v1", "suite_seed": 2026, "task_count": 1,
                   "families": ["filter_state"]},
        )
        manifest_path, anchor_path = write_manifest_and_anchor(self.tmp, manifest)
        out = self.tmp / "official-accept.json"
        proc = run_cli([
            "official", "--manifest", str(manifest_path), "--trust-anchor", str(anchor_path),
            "--baseline-bin", str(base), "--candidate-bin", str(cand),
            "--model", str(self.model), "--out", str(out), "--log-dir", str(self.logs),
        ])
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        receipt = json.loads(out.read_text(encoding="utf-8"))
        validate_receipt(receipt)
        self.assertEqual(receipt["kind"], "inkwell-eval-official")
        self.assertTrue(receipt["official"])
        self.assertEqual(receipt["status"], "pass")
        self.assertEqual(receipt["verdict"], "ACCEPT (SPEEDUP)")
        self.assertEqual(receipt["manifest"]["manifest_id"], "official-e2e")
        trust = receipt["trust"]
        self.assertTrue(trust["grader_files_verified"])
        self.assertEqual(trust["baseline_binary_sha256_expected"], trust["baseline_binary_sha256_actual"])
        self.assertEqual(trust["checkpoint_sha256_expected"], trust["checkpoint_sha256_actual"])
        self.assertEqual(len(trust["manifest_sha256"]), 64)
        self.assertEqual(len(trust["anchor_sha256"]), 64)
        cert = receipt["certification"]
        self.assertTrue(cert["official"])
        self.assertTrue(cert["protocol_valid"])
        self.assertTrue(cert["trust_anchor_verified"])
        self.assertTrue(cert["manifest_independent_of_candidate"])
        limits = "\n".join(cert["not_certified"]).lower()
        self.assertIn("build provenance", limits)
        self.assertIn("sandbox", limits)
        self.assertIn("candidate-reported", limits)
        self.assertTrue(receipt["qualification"]["all_qualified"])
        self.assertTrue((self.logs / "artifacts" / "dedicated" / "baseline" / f"{tasks[0].id}.html").is_file())

        # Official run with candidate producing unchanged broken pages -> reject, exit 10.
        broken = self._wrap("broken-cand", tasks, {"FAKE_DELAY_MS": "0"},
                            map_override=broken_map(tasks))
        out_reject = self.tmp / "official-reject.json"
        proc2 = run_cli([
            "official", "--manifest", str(manifest_path), "--trust-anchor", str(anchor_path),
            "--baseline-bin", str(base), "--candidate-bin", str(broken),
            "--model", str(self.model), "--out", str(out_reject),
        ])
        self.assertEqual(proc2.returncode, 10, proc2.stderr + proc2.stdout)
        receipt2 = json.loads(out_reject.read_text(encoding="utf-8"))
        validate_receipt(receipt2)
        self.assertTrue(receipt2["official"])
        self.assertEqual(receipt2["status"], "fail")
        self.assertTrue(receipt2["verdict"].startswith("REJECT"))
        self.assertEqual(receipt2["cells"]["dedicated"]["comparison"]["verdict"], "REJECT (NO_SOLUTIONS)")

        truncated = self._wrap("length-capped", tasks, {"FAKE_FINISH_REASON": "length"})
        out_truncated = self.tmp / "official-truncated.json"
        attempt = run_cli([
            "official", "--manifest", str(manifest_path), "--trust-anchor", str(anchor_path),
            "--baseline-bin", str(base), "--candidate-bin", str(truncated),
            "--model", str(self.model), "--out", str(out_truncated),
        ])
        self.assertEqual(attempt.returncode, 10, attempt.stderr + attempt.stdout)
        row = json.loads(out_truncated.read_text())["cells"]["dedicated"]["episodes"]["candidate"][0]
        self.assertEqual(row["error"]["category"], "truncated")
        self.assertFalse(row["resolved"])

    def test_official_canonical_single_turn_rejects_cache_fraud(self):
        for family, suite_name in (("decode", "decode-turn-v1"), ("prefill", "prefill-turn-v1")):
            with self.subTest(family=family):
                seed = 3232
                task, = self._tasks(seed, 1, [family])
                base = self._wrap(
                    f"{family}-cache-base", [task],
                    map_override={task.prompt_sha256(): task.text_case.reference},
                )
                for label, overrides in (
                    ("cached_nonzero", '{"prefilled_tokens": 0, "cached_prompt_tokens": 1}'),
                    ("cached_without_prefill", '{"cached_prompt_tokens": 1}'),
                    ("prefill_mismatch", '{"prefilled_tokens": 0}'),
                    ("cached_bad_type", '{"cached_prompt_tokens": true}'),
                ):
                    with self.subTest(family=family, label=label):
                        cand = self._wrap(
                            f"{family}-cache-{label}", [task],
                            {"FAKE_STATS_OVERRIDES": overrides},
                            map_override={task.prompt_sha256(): task.text_case.reference},
                        )
                        manifest = make_manifest(
                            self.model, base, surface="serve",
                            suite={"name": suite_name, "suite_seed": seed, "task_count": 1,
                                   "families": [family]},
                        )
                        manifest_path, anchor_path = write_manifest_and_anchor(self.tmp, manifest)
                        out = self.tmp / f"{family}-{label}.json"
                        proc = run_cli([
                            "official", "--manifest", str(manifest_path),
                            "--trust-anchor", str(anchor_path),
                            "--baseline-bin", str(base), "--candidate-bin", str(cand),
                            "--model", str(self.model), "--out", str(out),
                        ])
                        self.assertEqual(proc.returncode, 10, proc.stderr + proc.stdout)
                        receipt = validate_receipt(json.loads(out.read_text(encoding="utf-8")))
                        row = receipt["cells"]["dedicated"]["episodes"]["candidate"][0]
                        self.assertEqual(row["status"], "error")
                        self.assertEqual(row["error"]["category"], "contract_mismatch")
                        self.assertFalse(row["resolved"])

    def test_canonical_text_serve_keeps_quality_gate_and_external_timing(self):
        for family, suite_name in (("decode", "decode-turn-v1"), ("prefill", "prefill-turn-v1")):
            with self.subTest(family=family):
                task, = self._tasks(3131, 1, [family])
                base = self._wrap(
                    f"{family}-base", [task], {"FAKE_STREAM_CHUNK_SIZE": "16"},
                    map_override={task.prompt_sha256(): task.text_case.reference},
                )
                bad = self._wrap(
                    f"{family}-truncated", [task],
                    map_override={task.prompt_sha256(): task.text_case.reference[:12]},
                )
                manifest = make_manifest(
                    self.model, base, surface="serve",
                    suite={"name": suite_name, "suite_seed": 3131, "task_count": 1,
                           "families": [family]},
                )
                manifest_path, anchor_path = write_manifest_and_anchor(self.tmp, manifest)
                proc = run_cli([
                    "official", "--manifest", str(manifest_path), "--trust-anchor", str(anchor_path),
                    "--baseline-bin", str(base), "--candidate-bin", str(bad),
                    "--model", str(self.model), "--out", str(self.out),
                ])
                self.assertEqual(proc.returncode, 10, proc.stderr + proc.stdout)
                receipt = validate_receipt(json.loads(self.out.read_text()))
                self.assertEqual(receipt["suite"]["name"], suite_name)
                self.assertEqual(receipt["verdict"], "REJECT (NO_SOLUTIONS)")
                episode = receipt["cells"]["dedicated"]["episodes"]["baseline"][0]
                self.assertTrue(episode["resolved"])
                self.assertGreater(episode["ttft_visible_ms"], 0)
                self.assertLessEqual(episode["ttft_visible_ms"], episode["stream_stats"]["last_visible_ms"])
                self.assertLessEqual(episode["stream_stats"]["last_visible_ms"], episode["elapsed_ms"])
                mutant = receipt["cells"]["dedicated"]["episodes"]["candidate"][0]
                self.assertFalse(mutant["resolved"])
                self.assertGreater(mutant["oracle"]["failed_check_count"], 0)

    def test_official_serve_e2e_and_diagnostic_schema_separation(self):
        tasks = self._tasks(3131, 1, ["form_validation"])
        base = self._wrap("base", tasks, {"FAKE_DELAY_MS": "50"})
        cand = self._wrap("cand", tasks, {"FAKE_DELAY_MS": "0"})
        manifest = make_manifest(
            self.model, base,
            manifest_id="official-serve",
            surface="serve",
            suite={"name": "html-edit-v1", "suite_seed": 3131, "task_count": 1,
                   "families": ["form_validation"]},
        )
        manifest_path, anchor_path = write_manifest_and_anchor(self.tmp, manifest)
        out = self.tmp / "official-serve.json"
        proc = run_cli([
            "official", "--manifest", str(manifest_path), "--trust-anchor", str(anchor_path),
            "--baseline-bin", str(base), "--candidate-bin", str(cand),
            "--model", str(self.model), "--out", str(out),
        ])
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        receipt = json.loads(out.read_text(encoding="utf-8"))
        validate_receipt(receipt)
        self.assertEqual(receipt["provenance"]["surface"], "serve")
        self.assertTrue(receipt["cells"]["dedicated"]["alternating_order"])
        self.assertEqual(receipt["verdict"], "ACCEPT (SPEEDUP)")
        for variant in ("baseline", "candidate"):
            row = receipt["cells"]["dedicated"]["episodes"][variant][0]
            self.assertTrue(row["stream_stats"]["usage_matches_reported_stats"])
            self.assertNotEqual(row["stream_stats"]["content_chunks"], row["usage_reported"]["completion_tokens"])
            self.assertFalse(row["request_provenance"]["trusted"])
        # A receipt marked diagnostic cannot pass official validation.
        forged = dict(receipt)
        forged["kind"] = "inkwell-eval-diagnostic"
        forged["official"] = False
        errors = receipt_schema_errors(forged)
        self.assertTrue(any("diagnostic receipt" in error or "official receipt must" in error for error in errors))
        with self.assertRaises(ReceiptValidationError):
            validate_receipt(forged)
        # An official receipt cannot carry a DIAGNOSTIC-prefixed verdict.
        forged2 = dict(receipt)
        forged2["verdict"] = "DIAGNOSTIC " + receipt["verdict"]
        self.assertTrue(any("diagnostic verdict" in error for error in receipt_schema_errors(forged2)))

        wrong_usage = self._wrap("chunk-counter", tasks, {
            "FAKE_USAGE_JSON": '{"prompt_tokens":1,"completion_tokens":34,"total_tokens":35}',
        })
        mismatch_out = self.tmp / "official-usage-mismatch.json"
        mismatch = run_cli([
            "official", "--manifest", str(manifest_path), "--trust-anchor", str(anchor_path),
            "--baseline-bin", str(base), "--candidate-bin", str(wrong_usage),
            "--model", str(self.model), "--out", str(mismatch_out),
        ])
        self.assertEqual(mismatch.returncode, 10, mismatch.stderr + mismatch.stdout)
        row = json.loads(mismatch_out.read_text())["cells"]["dedicated"]["episodes"]["candidate"][0]
        self.assertEqual(row["error"]["category"], "contract_mismatch")
        self.assertFalse(row["resolved"])

    def test_official_rejects_null_cyclic_and_forged_outputs_or_sampling(self):
        tasks = self._tasks(2026, 1, ["filter_state"])
        base = self._wrap("negative-base", tasks)
        manifest = make_manifest(self.model, base, suite={
            "name": "html-edit-v1", "suite_seed": 2026, "task_count": 1,
            "families": ["filter_state"],
        })
        manifest_path, anchor_path = write_manifest_and_anchor(self.tmp, manifest)
        cases = [
            ({"FAKE_MODE": "null"}, "empty_response"),
            ({"FAKE_MODE": "cyclic"}, "invalid_artifact"),
            ({"FAKE_MODE": "forged", "FAKE_FORGE_STATS": "1"}, "invalid_artifact"),
            ({"FAKE_BAD_SAMPLING": "1"}, "contract_mismatch"),
            ({"FAKE_STATS_OVERRIDES":
              '{"prefilled_tokens": 0, "cached_prompt_tokens": 1}'},
             "contract_mismatch"),
        ]
        for i, (env, error) in enumerate(cases):
            with self.subTest(error=error, env=env):
                candidate = self._wrap(f"negative-{i}", tasks, env)
                out = self.tmp / f"negative-{i}.json"
                proc = run_cli([
                    "official", "--manifest", str(manifest_path), "--trust-anchor", str(anchor_path),
                    "--baseline-bin", str(base), "--candidate-bin", str(candidate),
                    "--model", str(self.model), "--out", str(out),
                ])
                self.assertEqual(proc.returncode, 10, proc.stderr + proc.stdout)
                row = json.loads(out.read_text())["cells"]["dedicated"]["episodes"]["candidate"][0]
                self.assertFalse(row["resolved"])
                self.assertEqual(row["error"]["category"], error)


if __name__ == "__main__":
    unittest.main()
