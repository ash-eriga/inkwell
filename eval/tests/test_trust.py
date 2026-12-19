"""Tests for official manifests, trust anchors, and trust failures."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import shutil
import unittest
from unittest import mock

from evaluator_fixtures import (
    EVAL_DIR, REPO_DIR, make_isolated_fixture, make_manifest, make_model, make_wrapper,
    reference_map, run_cli, temp_dir, write_manifest_and_anchor, write_map,
)
from inkwell_eval.protocol import CellSpec, PolicySpec, SamplingSpec
from inkwell_eval.runner import (
    DiagnosticRun, EvaluationError, OfficialRun, ParityRun, run_evaluation,
)
from inkwell_eval.scoring import validate_receipt
from inkwell_eval.tasks import generate_task
from inkwell_eval.trust import (
    FreshSplitSpec, TrustError, build_anchor_payload, fresh_split_from_manifest,
    generate_fresh_private_seed, load_trust, sha256_bytes, validate_manifest,
)


class ManifestValidationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = temp_dir("inkwell-trust-")
        self.model = make_model(self.tmp)
        self.base = make_wrapper(self.tmp, "base", {"FAKE_MODE": "null"})
        self.valid = make_manifest(self.model, self.base)
        self.manifest_path = self.tmp / "manifest.json"

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _validate(self, manifest):
        return validate_manifest(manifest, self.manifest_path, REPO_DIR)

    def test_valid_manifest_passes(self):
        self._validate(self.valid)

    def test_rejects_temperature_zero_and_bad_sampling(self):
        for mutate in (
            lambda m: m["sampling"].__setitem__("temperature", 0.0),
            lambda m: m["sampling"].__setitem__("temperature", -0.1),
            lambda m: m["sampling"].__setitem__("temperature", 2.1),
            lambda m: m["sampling"].__setitem__("top_p", 0.0),
            lambda m: m["sampling"].__setitem__("top_k", 1),
            lambda m: m["sampling"].__setitem__("min_p", 1.1),
            lambda m: m["sampling"].__setitem__("max_tokens", 0),
            lambda m: m["sampling"].__setitem__("stop", [""]),
        ):
            manifest = copy.deepcopy(self.valid)
            mutate(manifest)
            with self.assertRaises(TrustError):
                self._validate(manifest)

    def test_rejects_bad_identity_and_policy_fields(self):
        mutations = [
            lambda m: m.__setitem__("official", False),
            lambda m: m.__setitem__("kind", "something-else"),
            lambda m: m.__setitem__("surface", "bench"),
            lambda m: m["suite"].__setitem__("task_count", 0),
            lambda m: m["suite"].__setitem__("families", ["not-a-family"]),
            lambda m: m["suite"].__setitem__("families", []),
            lambda m: m["model"].__setitem__("checkpoint_sha256", "abc"),
            lambda m: m["baseline"].__setitem__("binary_sha256", "0" * 63),
            lambda m: m.__setitem__("cells", []),
            lambda m: m["cells"][0].__setitem__("profile", "laptop"),
            lambda m: m["policy"].__setitem__("quality_margin_tasks", 99),
            lambda m: m["policy"].__setitem__("speedup_threshold_pct", -1),
            lambda m: m["policy"].__setitem__("allow_diagnostic_overrides", True),
            lambda m: m["policy"].__setitem__("require_trust_anchor", False),
            lambda m: m["policy"].__setitem__("require_reference_qualification", False),
            lambda m: m.__setitem__("env", {"FAKE_MODE": "map"}),
            lambda m: m.__setitem__("env", {"INKWELL_Q4_KV_MODE": 3}),
        ]
        for mutate in mutations:
            manifest = copy.deepcopy(self.valid)
            mutate(manifest)
            with self.assertRaises(TrustError):
                self._validate(manifest)

    def test_manifest_inside_candidate_root_is_rejected(self):
        candidate_root = self.tmp / "candidate"
        candidate_root.mkdir()
        inside = candidate_root / "manifest.json"
        with self.assertRaises(TrustError) as ctx:
            validate_manifest(self.valid, inside, candidate_root)
        self.assertIn("inside the candidate/evaluated root", str(ctx.exception))

    def test_fresh_split_manifest_validation(self):
        self.assertIsNone(fresh_split_from_manifest(self.valid))
        manifest = copy.deepcopy(self.valid)
        manifest["fresh_split"] = {
            "enabled": True,
            "task_count": 1,
            "families": ["filter_state"],
            "seed_source": "cryptographic",
        }
        self._validate(manifest)
        spec = fresh_split_from_manifest(manifest)
        self.assertEqual(spec, FreshSplitSpec(task_count=1, families=("filter_state",), seed_source="cryptographic"))
        disabled = copy.deepcopy(manifest)
        disabled["fresh_split"]["enabled"] = False
        self._validate(disabled)
        self.assertIsNone(fresh_split_from_manifest(disabled))
        default_enabled = copy.deepcopy(manifest)
        default_enabled["fresh_split"] = {"task_count": 2, "families": ["filter_state", "accordion_nav"]}
        self._validate(default_enabled)
        self.assertEqual(fresh_split_from_manifest(default_enabled).seed_source, "cryptographic")
        mutations = [
            lambda m: m.__setitem__("fresh_split", "yes"),
            lambda m: m["fresh_split"].__setitem__("enabled", "yes"),
            lambda m: m["fresh_split"].__setitem__("task_count", 0),
            lambda m: m["fresh_split"].__setitem__("task_count", 65),
            lambda m: m["fresh_split"].__setitem__("task_count", True),
            lambda m: m["fresh_split"].__setitem__("families", []),
            lambda m: m["fresh_split"].__setitem__("families", ["unknown"]),
            lambda m: m["fresh_split"].__setitem__("families", ["filter_state", "filter_state"]),
            lambda m: m["fresh_split"].__setitem__("seed_source", "fixed"),
            lambda m: m["fresh_split"].__setitem__("suite_seed", 123),
            lambda m: m["fresh_split"].__setitem__("seed", 123),
            lambda m: m["fresh_split"].__setitem__("unexpected", True),
        ]
        for mutate in mutations:
            bad = copy.deepcopy(manifest)
            mutate(bad)
            with self.assertRaises(TrustError):
                self._validate(bad)


class TypedRunContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp = temp_dir("inkwell-typed-")
        self.model = make_model(self.tmp)
        self.base = make_wrapper(self.tmp, "base", {"FAKE_MODE": "null"})
        self.manifest = make_manifest(
            self.model, self.base,
            fresh_split={
                "enabled": True, "task_count": 1, "families": ["filter_state"],
                "seed_source": "cryptographic",
            },
        )
        self.manifest_path, self.anchor_path = write_manifest_and_anchor(self.tmp, self.manifest)
        self.candidate_root = self.tmp / "candidate"
        self.candidate_root.mkdir()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _trust(self):
        return load_trust(self.manifest_path, self.anchor_path, EVAL_DIR, self.candidate_root)

    def test_official_run_requires_trust_and_generates_private_fresh_seed(self):
        info = self._trust()
        run = OfficialRun.from_trust(
            info, baseline_bin=str(self.base), candidate_bin=str(self.base),
            model=str(self.model), argv=["official"],
        )
        self.assertIsInstance(run.fresh_split, FreshSplitSpec)
        self.assertIsNotNone(run.fresh_seed)
        self.assertGreater(run.fresh_seed, 0)
        self.assertLess(run.fresh_seed, 1 << 128)
        self.assertNotEqual(run.fresh_seed, run.suite_seed)
        self.assertNotIn(str(run.fresh_seed), repr(run))
        self.assertEqual(run.baseline_expected_sha, self.manifest["baseline"]["binary_sha256"])
        self.assertEqual(run.checkpoint_expected_sha, self.manifest["model"]["checkpoint_sha256"])
        with self.assertRaises(EvaluationError):
            OfficialRun.from_trust({}, baseline_bin=str(self.base), candidate_bin=str(self.base),
                                   model=str(self.model))
        legacy_manifest = copy.deepcopy(self.manifest)
        legacy_manifest.pop("fresh_split")
        legacy_dir = self.tmp / "legacy"
        legacy_dir.mkdir()
        legacy_path, legacy_anchor = write_manifest_and_anchor(legacy_dir, legacy_manifest)
        legacy_info = load_trust(legacy_path, legacy_anchor, EVAL_DIR, self.candidate_root)
        legacy_run = OfficialRun.from_trust(
            legacy_info, baseline_bin=str(self.base), candidate_bin=str(self.base), model=str(self.model),
        )
        self.assertIsNone(legacy_run.fresh_split)
        self.assertIsNone(legacy_run.fresh_seed)

    def test_run_evaluation_rejects_untyped_inputs(self):
        for value in ("official", {"mode": "official"}, None):
            with self.assertRaises(EvaluationError):
                run_evaluation(value)  # type: ignore[arg-type]

    def test_diagnostic_run_is_distinct_type(self):
        cell = CellSpec("diagnostic", "dedicated", 4096, "none", None)
        sampling = SamplingSpec(0.7, 0.95, 40, 0.05, 1024, 42)
        policy = PolicySpec()
        diag = DiagnosticRun(
            baseline_bin=str(self.base), candidate_bin=str(self.base), model=str(self.model),
            surface_name="run", cells=(cell,), sampling=sampling, policy=policy,
            suite_seed=1, task_count=1, families=("filter_state",),
            quality_margin_tasks=0, speedup_threshold_pct=0.0,
        )
        self.assertFalse(hasattr(diag, "trust_info"))
        self.assertFalse(hasattr(diag, "fresh_split"))

    def test_fresh_seed_draws_from_csprng_and_avoids_exclusions(self):
        with mock.patch("inkwell_eval.trust.secrets.randbits", side_effect=[5, 5, 9]) as randbits:
            seed = generate_fresh_private_seed(exclude=(5,))
        self.assertEqual(seed, 9)
        self.assertEqual(randbits.call_count, 3)
        self.assertEqual(randbits.call_args.args, (128,))


class ParityEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = temp_dir("inkwell-parity-")
        self.path = self.tmp / "gpu-parity.json"

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _write(self, obj):
        self.path.write_text(json.dumps(obj), encoding="utf-8")
        return self.path

    def test_reads_legacy_gpu_parity_without_reward(self):
        evidence = {
            "schema_version": 1,
            "cuda_tests": {"passed": 6, "failed": 0, "ignored": 0},
            "cli_parity": "passed",
            "status": "pass",
            "binary_sha256": "a" * 64,
            "commit": "abc",
        }
        run = ParityRun.from_path(self._write(evidence), expected_binary_sha256="a" * 64)
        self.assertFalse(run.reward_eligible)
        self.assertEqual(run.status, "pass")
        self.assertEqual(run.cli_parity, "passed")
        self.assertEqual(run.binary_sha256, "a" * 64)
        self.assertEqual(len(run.evidence_sha256), 64)
        self.assertFalse(run.summary()["reward_eligible"])
        with self.assertRaises(EvaluationError):
            ParityRun.from_path(self.path, expected_binary_sha256="b" * 64)

    def test_rejects_receipts_and_malformed_parity_evidence(self):
        cases = [
            {"schema_version": 1, "kind": "inkwell-eval-official", "cuda_tests": {}, "cli_parity": "passed"},
            {"schema_version": 1, "kind": "hillclimb", "cuda_tests": {}, "cli_parity": "passed"},
            {"schema_version": 1, "cuda_tests": {}, "cli_parity": "passed", "verdict": "ACCEPT"},
            {"schema_version": 1, "cuda_tests": {}, "cli_parity": "passed", "cells": {}},
            {"schema_version": 1, "cuda_tests": {}, "cli_parity": "passed", "trust": {}},
            {"schema_version": 2, "cuda_tests": {}, "cli_parity": "passed"},
            {"schema_version": 1, "cli_parity": "passed"},
            {"schema_version": 1, "cuda_tests": {}},
        ]
        for index, case in enumerate(cases):
            path = self.tmp / f"bad-{index}.json"
            path.write_text(json.dumps(case), encoding="utf-8")
            with self.subTest(case=case):
                with self.assertRaises(EvaluationError):
                    ParityRun.from_path(path)


class AnchorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = temp_dir("inkwell-anchor-")
        self.model = make_model(self.tmp)
        self.base = make_wrapper(self.tmp, "base", {"FAKE_MODE": "null"})
        self.manifest = make_manifest(self.model, self.base)
        self.manifest_path, self.anchor_path = write_manifest_and_anchor(self.tmp, self.manifest)
        self.candidate_root = self.tmp / "candidate"
        self.candidate_root.mkdir()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_valid_trust_loads(self):
        info = load_trust(self.manifest_path, self.anchor_path, EVAL_DIR, self.candidate_root)
        self.assertEqual(info["manifest"]["manifest_id"], "test-manifest")
        self.assertTrue(info["anchor"]["grader_files"])

    def test_manifest_mutation_after_anchor_is_rejected(self):
        raw = self.manifest_path.read_text(encoding="utf-8").replace("test-manifest", "tampered")
        self.manifest_path.write_text(raw, encoding="utf-8")
        with self.assertRaises(TrustError) as ctx:
            load_trust(self.manifest_path, self.anchor_path, EVAL_DIR, self.candidate_root)
        self.assertIn("does not match trust anchor manifest_sha256", str(ctx.exception))

    def test_anchor_grader_file_mismatch_is_rejected(self):
        anchor = json.loads(self.anchor_path.read_text(encoding="utf-8"))
        anchor["grader_files"]["evaluator.py"] = "0" * 64
        self.anchor_path.write_text(json.dumps(anchor), encoding="utf-8")
        with self.assertRaises(TrustError) as ctx:
            load_trust(self.manifest_path, self.anchor_path, EVAL_DIR, self.candidate_root)
        self.assertIn("grader file hash mismatch", str(ctx.exception))

    def test_anchor_grader_file_set_mismatch_is_rejected(self):
        anchor = json.loads(self.anchor_path.read_text(encoding="utf-8"))
        anchor["grader_files"].pop("evaluator.py")
        self.anchor_path.write_text(json.dumps(anchor), encoding="utf-8")
        with self.assertRaises(TrustError) as ctx:
            load_trust(self.manifest_path, self.anchor_path, EVAL_DIR, self.candidate_root)
        self.assertIn("grader_files set mismatch", str(ctx.exception))

    def test_missing_anchor_and_in_candidate_paths_rejected(self):
        with self.assertRaises(TrustError):
            load_trust(self.manifest_path, self.tmp / "missing.json", EVAL_DIR, self.candidate_root)
        candidate_root = self.tmp / "repo"
        candidate_root.mkdir()
        inside_manifest = candidate_root / "manifest.json"
        inside_manifest.write_text(self.manifest_path.read_text(encoding="utf-8"), encoding="utf-8")
        # Re-anchor the moved manifest so only the in-candidate location is the issue.
        raw = inside_manifest.read_bytes()
        anchor_obj = build_anchor_payload(EVAL_DIR, sha256_bytes(raw), issued_by="test")
        anchor_path = self.tmp / "anchor2.json"
        anchor_path.write_text(json.dumps(anchor_obj), encoding="utf-8")
        with self.assertRaises(TrustError) as ctx:
            load_trust(inside_manifest, anchor_path, EVAL_DIR, candidate_root)
        self.assertIn("inside the candidate/evaluated root", str(ctx.exception))
        inside_anchor = candidate_root / "anchor.json"
        inside_anchor.write_text(anchor_path.read_text(encoding="utf-8"), encoding="utf-8")
        with self.assertRaises(TrustError) as ctx2:
            load_trust(self.manifest_path, inside_anchor, EVAL_DIR, candidate_root)
        self.assertIn("inside the candidate/evaluated root", str(ctx2.exception))


class OfficialCliTrustRejectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = temp_dir("inkwell-official-trust-")
        self.model = make_model(self.tmp)
        self.task = generate_task(4242, 0, family="filter_state")
        self.map_path = write_map(self.tmp / "map.json", reference_map([self.task]))
        self.base = make_wrapper(
            self.tmp, "base",
            {"FAKE_MAP_FILE": str(self.map_path), "FAKE_MODE": "map", "FAKE_DELAY_MS": "0"},
        )
        self.cand = make_wrapper(
            self.tmp, "cand",
            {"FAKE_MAP_FILE": str(self.map_path), "FAKE_MODE": "map", "FAKE_DELAY_MS": "0"},
        )
        self.manifest = make_manifest(
            self.model, self.base,
            suite={"name": "html-edit-v1", "suite_seed": 4242, "task_count": 1,
                   "families": ["filter_state"]},
        )

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _official(self, manifest=None, extra=None, out_name="out.json"):
        manifest = manifest or self.manifest
        manifest_path, anchor_path = write_manifest_and_anchor(self.tmp, manifest)
        out = self.tmp / out_name
        args = [
            "official", "--manifest", str(manifest_path), "--trust-anchor", str(anchor_path),
            "--baseline-bin", str(self.base), "--candidate-bin", str(self.cand),
            "--model", str(self.model), "--out", str(out),
        ] + (extra or [])
        proc = run_cli(args, timeout=120)
        return proc, out

    def test_official_rejects_sampling_override_flags(self):
        proc, out = self._official(extra=["--temperature", "0"])
        self.assertEqual(proc.returncode, 2)
        self.assertIn("unrecognized arguments", proc.stderr)
        self.assertFalse(out.exists())

    def test_official_rejects_baseline_hash_mismatch_without_receipt(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["baseline"]["binary_sha256"] = "0" * 64
        proc, out = self._official(manifest)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("baseline binary sha256", proc.stderr)
        self.assertFalse(out.exists())

    def test_official_rejects_checkpoint_hash_mismatch_without_receipt(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["model"]["checkpoint_sha256"] = "1" * 64
        proc, out = self._official(manifest)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("checkpoint sha256", proc.stderr)
        self.assertFalse(out.exists())

    def test_official_rejects_manifest_inside_candidate_root(self):
        manifest_path, anchor_path = write_manifest_and_anchor(self.tmp, self.manifest)
        candidate_root = self.tmp / "repo-tree"
        candidate_root.mkdir()
        inside = candidate_root / "manifest.json"
        raw = manifest_path.read_bytes()
        inside.write_bytes(raw)
        anchor = build_anchor_payload(EVAL_DIR, sha256_bytes(raw), issued_by="test")
        anchor_candidate = candidate_root / "anchor.json"
        anchor_candidate.write_text(json.dumps(anchor), encoding="utf-8")
        out = self.tmp / "out-inside.json"
        proc = run_cli([
            "official", "--manifest", str(inside), "--trust-anchor", str(anchor_candidate),
            "--baseline-bin", str(self.base), "--candidate-bin", str(self.cand),
            "--model", str(self.model), "--out", str(out),
            "--candidate-root", str(candidate_root),
        ])
        self.assertEqual(proc.returncode, 2)
        self.assertIn("inside the candidate/evaluated root", proc.stderr)
        self.assertFalse(out.exists())


class OfficialFreshSplitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = temp_dir("inkwell-fresh-split-")
        self.model = make_model(self.tmp)
        self.cal_task = generate_task(4242, 0, family="filter_state")
        self.out = self.tmp / "official.json"

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _fixture(self, name, mapping, delay_ms="0"):
        return make_isolated_fixture(
            self.tmp, name, {"FAKE_DELAY_MS": delay_ms}, mapping,
        )

    def _manifest(self, base, fresh_split):
        return make_manifest(
            self.model, base,
            manifest_id="fresh-split-test",
            suite={"name": "html-edit-v1", "suite_seed": 4242, "task_count": 1,
                   "families": ["filter_state"]},
            fresh_split=fresh_split,
        )

    def test_fresh_split_reject_blocks_combined_accept(self):
        mapping = reference_map([self.cal_task])
        base = self._fixture("base-reject", mapping, delay_ms="120")
        cand = self._fixture("cand-reject", mapping, delay_ms="0")
        manifest = self._manifest(base, {
            "enabled": True, "task_count": 1, "families": ["filter_state"],
            "seed_source": "cryptographic",
        })
        manifest_path, anchor_path = write_manifest_and_anchor(self.tmp, manifest)
        proc = run_cli([
            "official", "--manifest", str(manifest_path), "--trust-anchor", str(anchor_path),
            "--baseline-bin", str(base), "--candidate-bin", str(cand),
            "--model", str(self.model), "--out", str(self.out),
        ])
        self.assertEqual(proc.returncode, 10, proc.stderr + proc.stdout)
        receipt = json.loads(self.out.read_text(encoding="utf-8"))
        validate_receipt(receipt)
        self.assertEqual(set(receipt["cells"]), {"dedicated", "fresh:dedicated"})
        self.assertEqual(receipt["splits"]["calibration"]["verdict"], "ACCEPT (SPEEDUP)")
        self.assertTrue(receipt["splits"]["fresh"]["verdict"].startswith("REJECT"))
        self.assertTrue(receipt["verdict"].startswith("REJECT"))
        self.assertEqual(receipt["status"], "fail")
        fresh = receipt["splits"]["fresh"]
        self.assertEqual(fresh["seed_source"], "cryptographic")
        self.assertNotEqual(fresh["suite_seed"], receipt["suite"]["suite_seed"])
        self.assertEqual(len(receipt["qualification"]["tasks"]), 2)
        self.assertIn("split calibration:", proc.stdout)
        self.assertIn("split fresh:", proc.stdout)
        self.assertNotIn(str(fresh["suite_seed"]), proc.stdout)

    def test_fresh_split_both_accept_same_invocation(self):
        from evaluator import main as evaluator_main

        fresh_seed = 7777
        fresh_task = generate_task(fresh_seed, 0, family="filter_state")
        mapping = reference_map([self.cal_task, fresh_task])
        base = self._fixture("base-accept", mapping, delay_ms="120")
        cand = self._fixture("cand-accept", mapping, delay_ms="0")
        manifest = self._manifest(base, {
            "enabled": True, "task_count": 1, "families": ["filter_state"],
            "seed_source": "cryptographic",
        })
        manifest_path, anchor_path = write_manifest_and_anchor(self.tmp, manifest)
        stdout = io.StringIO()
        with mock.patch("inkwell_eval.trust.secrets.randbits", return_value=fresh_seed):
            with contextlib.redirect_stdout(stdout):
                rc = evaluator_main([
                    "official", "--manifest", str(manifest_path),
                    "--trust-anchor", str(anchor_path),
                    "--baseline-bin", str(base), "--candidate-bin", str(cand),
                    "--model", str(self.model), "--out", str(self.out),
                ])
        self.assertEqual(rc, 0, stdout.getvalue())
        receipt = json.loads(self.out.read_text(encoding="utf-8"))
        validate_receipt(receipt)
        self.assertEqual(set(receipt["cells"]), {"dedicated", "fresh:dedicated"})
        self.assertEqual(receipt["splits"]["calibration"]["verdict"], "ACCEPT (SPEEDUP)")
        self.assertEqual(receipt["splits"]["fresh"]["verdict"], "ACCEPT (SPEEDUP)")
        self.assertTrue(receipt["verdict"].startswith("ACCEPT"))
        self.assertEqual(receipt["status"], "pass")
        self.assertEqual(receipt["splits"]["fresh"]["suite_seed"], fresh_seed)
        self.assertEqual(
            receipt["splits"]["fresh"]["suite"]["tasks"][0]["id"],
            fresh_task.id,
        )
        self.assertNotIn(str(fresh_seed), stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
