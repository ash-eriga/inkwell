"""Replay tests for fraud/negative receipt scenarios."""

from __future__ import annotations

import json
import shutil
import unittest

from evaluator_fixtures import EVAL_DIR, run_cli, temp_dir
from inkwell_eval.scoring import receipt_schema_errors

REPLAYS_DIR = EVAL_DIR / "tests" / "replays"


class ReplayFixtureTests(unittest.TestCase):
    def test_replay_cli_accepts_all_saved_fixtures(self):
        proc = run_cli(["replay", "--fixtures-dir", str(REPLAYS_DIR)], timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        fixtures = sorted(REPLAYS_DIR.glob("*.json"))
        self.assertGreaterEqual(len(fixtures), 12)
        self.assertIn(f"replay fixtures: {len(fixtures)}/{len(fixtures)} passed", proc.stdout)
        self.assertIn("PASS valid_official_receipt", proc.stdout)
        self.assertIn("PASS valid_diagnostic_receipt", proc.stdout)
        self.assertIn("PASS reject_accept_zero_resolutions", proc.stdout)
        self.assertIn("PASS reject_accept_lower_quality", proc.stdout)
        self.assertIn("PASS reject_baseline_hash_mismatch", proc.stdout)

    def test_each_fixture_matches_schema_expectation(self):
        for path in sorted(REPLAYS_DIR.glob("*.json")):
            with self.subTest(fixture=path.name):
                fixture = json.loads(path.read_text(encoding="utf-8"))
                errors = receipt_schema_errors(fixture["receipt"])
                self.assertEqual(len(errors) == 0, fixture["expect_valid"], errors)
                if not fixture["expect_valid"]:
                    joined = " | ".join(errors)
                    for needle in fixture.get("expected_error_contains", []):
                        self.assertIn(needle, joined)

    def test_replay_cli_fails_on_unexpected_fixture(self):
        tmp = temp_dir("inkwell-replay-")
        try:
            valid = json.loads((REPLAYS_DIR / "valid_official_receipt.json").read_text(encoding="utf-8"))
            broken = dict(valid)
            broken["name"] = "mutated"
            broken["expect_valid"] = True
            broken["receipt"] = json.loads(json.dumps(valid["receipt"]))
            broken["receipt"]["trust"]["baseline_binary_sha256_actual"] = "f" * 64
            (tmp / "mutated.json").write_text(json.dumps(broken), encoding="utf-8")
            proc = run_cli(["replay", "--fixtures-dir", str(tmp)], timeout=60)
            self.assertEqual(proc.returncode, 1)
            self.assertIn("FAIL mutated", proc.stdout)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_reject_receipt_schema_does_not_mutate_input(self):
        fixture = json.loads((REPLAYS_DIR / "valid_diagnostic_receipt.json").read_text(encoding="utf-8"))
        before = json.dumps(fixture)
        errors = receipt_schema_errors(fixture["receipt"])
        self.assertEqual(errors, [])
        self.assertEqual(json.dumps(fixture), before)


class OfficialReceiptForgeryTests(unittest.TestCase):
    """Mutate a real runner-shaped receipt and require the schema to catch it."""

    def setUp(self):
        fixture = json.loads((REPLAYS_DIR / "valid_official_receipt.json").read_text(encoding="utf-8"))
        self.valid = fixture["receipt"]
        self.assertEqual(receipt_schema_errors(self.valid), [])

    def _errors(self, mutate):
        receipt = json.loads(json.dumps(self.valid))
        mutate(receipt)
        return receipt_schema_errors(receipt)

    def _assert_errors(self, mutate, *needles):
        errors = self._errors(mutate)
        self.assertTrue(errors, "mutated receipt unexpectedly validated")
        joined = " | ".join(errors)
        for needle in needles:
            self.assertIn(needle, joined)
        return errors

    def test_rejects_summary_forgery_against_unchanged_episodes(self):
        def forge_summary(receipt):
            cell = receipt["cells"]["dedicated"]
            cell["comparison"]["metrics"]["candidate"]["cost_per_solved_ms"] = 1.0
            cell["comparison"]["metrics"]["cost_per_solved_delta_pct"] = -99.0
            cell["comparison"]["verdict"] = "ACCEPT (NEUTRAL)"
        self._assert_errors(
            forge_summary,
            "does not match recomputation from episode rows",
            "metrics do not match recomputation",
            "verdict forged",
        )

    def test_rejects_accept_summary_when_episodes_are_slower(self):
        def slow_candidate(receipt):
            for episode in receipt["cells"]["dedicated"]["episodes"]["candidate"]:
                episode["elapsed_ms"] = 1_000_000.0
        self._assert_errors(
            slow_candidate,
            "comparison does not match recomputation from episode rows",
            "verdict forged",
            "metrics do not match recomputation",
        )

    def test_rejects_forged_top_level_verdict_overall_and_status(self):
        def forge_top_level(receipt):
            receipt["verdict"] = "REJECT (REGRESSION)"
            receipt["overall"]["verdict"] = "REJECT (REGRESSION)"
            receipt["status"] = "fail"
        self._assert_errors(
            forge_top_level,
            "receipt.overall does not match recomputed overall verdict",
            "receipt.verdict",
            "does not match recomputed overall verdict",
            "status",
            "does not match recomputed status",
        )

    def test_rejects_omitted_task_and_episode_rows(self):
        def omit_task(receipt):
            receipt["suite"]["tasks"].pop()
        self._assert_errors(
            omit_task,
            "suite.tasks row count",
            "omitted or extra task row",
            "missing generated task rows",
        )

        def omit_episode(receipt):
            receipt["cells"]["dedicated"]["episodes"]["baseline"].pop()
        self._assert_errors(
            omit_episode,
            "episodes.baseline row count",
            "omitted or extra episode row",
        )

    def test_rejects_swapped_task_rows_and_swapped_seeds(self):
        def swap_tasks(receipt):
            tasks = receipt["suite"]["tasks"]
            tasks[0], tasks[1] = tasks[1], tasks[0]
        self._assert_errors(swap_tasks, "suite.tasks rows are swapped or reordered")

        def swap_task_seeds(receipt):
            tasks = receipt["suite"]["tasks"]
            for key in ("seed", "request_seed"):
                tasks[0][key], tasks[1][key] = tasks[1][key], tasks[0][key]
        self._assert_errors(swap_task_seeds, "suite.tasks[0] seed mismatch", "suite.tasks[1] seed mismatch")

        def swap_episode_rows(receipt):
            rows = receipt["cells"]["dedicated"]["episodes"]["baseline"]
            rows[0], rows[1] = rows[1], rows[0]
        self._assert_errors(
            swap_episode_rows,
            "task row mismatch",
            "omitted or swapped task row",
            "seed mismatch",
        )

    def test_rejects_omitted_cell_rows_and_incompatible_profiles(self):
        def omit_cell(receipt):
            receipt["cells"] = {"other": receipt["cells"].pop("dedicated")}
        self._assert_errors(
            omit_cell,
            "cells is missing manifest cell rows",
            "cells contains unexpected cell rows",
        )

        def wrong_profile(receipt):
            receipt["cells"]["dedicated"]["cell"]["profile"] = "desktop"
        self._assert_errors(
            wrong_profile,
            "incompatible cell profile",
            "cell metadata does not match manifest cell",
        )

        def wrong_manifest_cell_profile(receipt):
            receipt["manifest"]["cells"][0]["profile"] = "desktop"
        self._assert_errors(
            wrong_manifest_cell_profile,
            "provenance.cells does not match manifest cells/profiles",
            "incompatible cell profile",
        )

        def wrong_cell_surface(receipt):
            receipt["cells"]["dedicated"]["surface"] = "serve"
        self._assert_errors(wrong_cell_surface, "does not match manifest surface")

        def wrong_ctx(receipt):
            receipt["cells"]["dedicated"]["cell"]["ctx"] = 8192
        self._assert_errors(wrong_ctx, "cell metadata does not match manifest cell")

        def wrong_runtime(receipt):
            row = receipt["cells"]["dedicated"]["episodes"]["candidate"][0]
            row["request_provenance"]["backend"]["runtime"]["kv_mode"] = "fp16_vram"
        self._assert_errors(wrong_runtime, "verdict forged")

    def test_rejects_resolved_rows_without_oracle_or_protocol_evidence(self):
        def wrong_oracle(receipt):
            receipt["cells"]["dedicated"]["episodes"]["candidate"][0]["oracle"]["passed"] = False
        self._assert_errors(wrong_oracle, "resolution contradicts oracle or status")

        def no_provenance(receipt):
            receipt["cells"]["dedicated"]["episodes"]["candidate"][0].pop("request_provenance")
        self._assert_errors(no_provenance, "resolved without complete episode evidence")

    def test_rejects_manifest_metric_task_and_hash_mismatch(self):
        def change_threshold(receipt):
            receipt["manifest"]["policy"]["speedup_threshold_pct"] = 50.0
        self._assert_errors(
            change_threshold,
            "does not match recomputation from episode rows",
            "verdict forged",
        )

        def change_task_count(receipt):
            receipt["manifest"]["suite"]["task_count"] = 3
        self._assert_errors(
            change_task_count,
            "suite.task_count does not match manifest task count",
            "does not match generated task_count",
        )

        def change_seed_base(receipt):
            receipt["manifest"]["sampling"]["seed_base"] = 99
        self._assert_errors(
            change_seed_base,
            "provenance.sampling does not match manifest sampling",
            "seed mismatch",
        )

        def change_baseline_hash(receipt):
            receipt["manifest"]["baseline"]["binary_sha256"] = "0" * 64
        self._assert_errors(
            change_baseline_hash,
            "trust.baseline_binary_sha256_expected does not match manifest baseline hash",
        )

        def change_manifest_surface(receipt):
            receipt["manifest"]["surface"] = "serve"
        self._assert_errors(
            change_manifest_surface,
            "provenance.surface does not match manifest surface",
        )

        def invalid_manifest_profile(receipt):
            receipt["manifest"]["cells"][0]["profile"] = "laptop"
        self._assert_errors(
            invalid_manifest_profile,
            "manifest snapshot invalid",
            "must be 'desktop' or 'dedicated'",
        )

    def test_replay_cli_rejects_mutated_official_fixture(self):
        tmp = temp_dir("inkwell-replay-negative-")
        try:
            fixture = json.loads((REPLAYS_DIR / "valid_official_receipt.json").read_text(encoding="utf-8"))
            mutated = json.loads(json.dumps(fixture))
            mutated["name"] = "forged_summary"
            mutated["expect_valid"] = False
            mutated["expected_error_contains"] = ["summary tampering"]
            mutated["receipt"]["cells"]["dedicated"]["comparison"]["verdict"] = "REJECT (REGRESSION)"
            (tmp / "forged_summary.json").write_text(json.dumps(mutated), encoding="utf-8")
            proc = run_cli(["replay", "--fixtures-dir", str(tmp)], timeout=60)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertIn("PASS forged_summary", proc.stdout)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
