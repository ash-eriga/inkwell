"""Targeted tests for canonical suite identities, manifests, and receipts."""

from __future__ import annotations

import copy
import unittest
from pathlib import Path

import evaluator_fixtures  # noqa: F401  (adds eval/ to sys.path)
from inkwell_eval import (
    CANONICAL_STARTUP_CAP_S, EVALUATOR_VERSION, KIND_MANIFEST, KIND_OFFICIAL,
    KIND_QUALIFICATION, SCHEMA_VERSION, WARMUP_TIMEOUT_S, get_suite_name,
)
from inkwell_eval.protocol import seed_for_index
from inkwell_eval.scoring import (
    canonical_preparation_issues, compare_cell, overall_verdict, receipt_schema_errors,
)
from inkwell_eval.tasks import generate_task
from inkwell_eval.trust import TrustError, fresh_split_from_manifest, validate_manifest

CANONICAL = {
    "pi_html": "pi-html-v1",
    "decode": "decode-turn-v1",
    "prefill": "prefill-turn-v1",
}


def _manifest(family: str, **overrides):
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "kind": KIND_MANIFEST,
        "official": True,
        "manifest_id": "canonical-test",
        "suite": {
            "name": CANONICAL[family],
            "suite_seed": 4242,
            "task_count": 1,
            "families": [family],
        },
        "model": {"checkpoint_sha256": "a" * 64},
        "surface": "serve",
        "cells": [
            {
                "name": "dedicated",
                "profile": "dedicated",
                "ctx": 4096,
                "effort": "none",
                "kv_mode": None,
            }
        ],
        "sampling": {
            "temperature": 0.7,
            "top_p": 0.95,
            "top_k": 40,
            "min_p": 0.05,
            "max_tokens": 1024,
            "seed_base": 42,
        },
        "policy": {
            "timeout_s": 30,
            "max_output_bytes": 262144,
            "server_startup_timeout_s": 60,
            "quality_margin_tasks": 0,
            "speedup_threshold_pct": 0.0,
            "require_reference_qualification": True,
            "require_trust_anchor": True,
            "allow_diagnostic_overrides": False,
        },
        "baseline": {"binary_sha256": "b" * 64},
    }
    manifest.update(overrides)
    return manifest


def _qualification_row(task, family: str) -> dict:
    row = {
        "schema_version": SCHEMA_VERSION,
        "kind": KIND_QUALIFICATION,
        "evaluator_version": EVALUATOR_VERSION,
        "task_id": task.id,
        "family": family,
        "qualified": True,
        "viewports": ["desktop", "mobile"] if family == "pi_html" else [],
        "oracle_driver_sha256": "f" * 64,
        "reference": {
            "passed": True,
            "check_count": 12,
            "failed_check_count": 0,
            "failed_checks": [],
        },
        "null_page": {
            "passed": False,
            "failed_check_count": 3,
            "sample_failed_checks": [],
        },
        "null_empty": {"passed": False, "error": "empty response"},
        "checks": [],
    }
    if family in ("decode", "prefill"):
        row["text_probes"] = {
            "prompt_echo": True,
            "truncated_reference": True,
            "repetition": True,
        }
        if family == "decode":
            row["text_probes"].update({"stub": True, "buggy": True})
    return row


def _serve_chat_provenance(seed: int) -> dict:
    return {
        "schema": 1,
        "surface": "serve_chat",
        "strict_eval": True,
        "effort": 0.0,
        "backend": {
            "backend": "engine",
            "runtime": {},
            "model_path": "/inkwell-model/model",
            "max_ctx": 4096,
            "sampling_config": {"state": "loaded", "do_sample": True},
        },
        "sampling": {
            "resolved": {
                "do_sample": True,
                "temperature": 0.7,
                "top_k": 40,
                "top_p": 0.95,
                "min_p": 0.05,
                "model_path": "/inkwell-model/model",
                "max_ctx": 4096,
                "seed": seed,
                "max_tokens": 1024,
                "stop": [],
                "chat_mode": True,
                "repeat_penalty": 1.0,
                "presence_penalty": 0.0,
                "frequency_penalty": 0.0,
            },
            "provenance": {
                "fields": [
                    {"field": "temperature", "source": "checkpoint_config"},
                    {"field": "top_k", "source": "checkpoint_config"},
                    {"field": "top_p", "source": "checkpoint_config"},
                    {"field": "min_p", "source": "checkpoint_config"},
                ]
            },
        },
        "trusted": False,
    }


def _pi_candidate_stats(prompt_tokens: int, completion_tokens: int) -> dict:
    return {
        "schema": 1,
        "finish_reason": "stop",
        "prompt_tokens": prompt_tokens,
        "prefilled_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "prefill_ms": 1.0,
        "decode_ms": 0.5,
        "trusted": False,
    }


def _pi_turn(index: int, seed: int) -> dict:
    reasons = ("tool_calls", "tool_calls", "stop")
    prompt_tokens = (10, 20, 30)[index]
    completion_tokens = (5, 4, 6)[index]
    usage = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }
    roles = (
        ["system", "user"],
        ["system", "user", "assistant", "tool"],
        ["system", "user", "assistant", "tool", "assistant", "tool"],
    )[index]
    call_ids = ("call_read", "call_edit")
    names = ("read", "edit")
    request = {
        "model": "/inkwell-model/model",
        "cap_field": "max_completion_tokens",
        "cap_value": 1024,
        "seed": seed,
        "reasoning_effort": None,
        "sampling_overrides": [],
        "stream": True,
        "include_usage": True,
        "messages_count": len(roles),
        "roles": roles,
        "assistant_tool_calls": [
            {"message_index": 2 + 2 * i, "id": call_ids[i], "name": names[i]}
            for i in range(index)
        ],
        "tool_call_associations": [
            {"message_index": 3 + 2 * i, "tool_call_id": call_ids[i],
             "assistant_message_index": 2 + 2 * i, "name": names[i]}
            for i in range(index)
        ],
        "tool_names": ["read", "edit"],
        "request_bytes": 200 + index * 50,
    }
    response = {
        "status": 200,
        "content_type": "text/event-stream",
        "wire_bytes": 1000 + index * 100,
        "content_bytes": 40 if index == 2 else 0,
        "reasoning_bytes": 0,
        "sse_events": 5,
        "done_sentinel": True,
        "finish_reason": reasons[index],
        "tool_calls": [{"index": 0, "id": call_ids[index], "name": names[index]}] if index < 2 else [],
        "usage": usage,
        "terminal_ok": True,
        "elapsed_ms": 300.0 + index * 100,
        "ttft_visible_ms": 100.0 if index == 2 else None,
        "last_visible_ms": 250.0 if index == 2 else None,
    }
    return {
        "path": "/v1/chat/completions",
        "errors": [],
        "index": index,
        "request_bytes": request["request_bytes"],
        "request": request,
        "response": response,
        "request_provenance": _serve_chat_provenance(seed),
        "candidate_reported_stats": _pi_candidate_stats(prompt_tokens, completion_tokens),
    }


def _pi_agent_proof() -> dict:
    return {
        "version": "1.10.0",
        "tools": [
            {
                "toolCallId": "call_read",
                "toolName": "read",
                "isError": False,
                "ended_ms": 12.5,
                "args": {"keys": ["path"], "path": "/workspace/index.html"},
                "started_toolName": "read",
            },
            {
                "toolCallId": "call_edit",
                "toolName": "edit",
                "isError": False,
                "ended_ms": 22.5,
                "args": {"keys": ["path", "edits"], "path": "/workspace/index.html", "edit_count": 1},
                "started_toolName": "edit",
            },
        ],
    }


def _episode(task, family: str, variant: str, elapsed_ms: float) -> dict:
    row = {
        "variant": variant,
        "task_id": task.id,
        "seed": 42,
        "status": "ok",
        "error": None,
        "elapsed_ms": elapsed_ms,
        "ttft_visible_ms": None,
        "ttft_reasoning_ms": None,
        "output_bytes": 100,
        "output_sha256": "1" * 64,
        "artifact_sha256": "2" * 64,
        "finish_reason": "stop",
        "usage_reported": {
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "total_tokens": 30,
        },
        "stream_stats": {},
        "stderr_excerpt": None,
        "exit_code": 0,
        "candidate_reported_stats": {"prompt_tokens": 30, "prefilled_tokens": 30,
                                     "completion_tokens": 20, "trusted": False},
        "request_provenance": {"surface": "serve_chat", "backend": {}, "trusted": False},
        "session_id": f"dedicated-round0-{variant}",
        "oracle": {
            "evaluated": True,
            "passed": True,
            "failed_check_count": 0,
            "failed_checks": [],
        },
        "resolved": True,
        "task_family": family,
    }
    if family == "pi_html":
        turns = [_pi_turn(index, 42) for index in range(3)]
        row["ttft_visible_ms"] = None
        row["wire_turns"] = turns
        row["agent_proof"] = _pi_agent_proof()
        row["usage_reported"] = {
            key: sum(turn["response"]["usage"][key] for turn in turns)
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")
        }
        row["candidate_reported_stats"] = None
        row["request_provenance"] = copy.deepcopy(turns[-1]["request_provenance"])
        row["stream_stats"] = {
            "chat_requests": 3,
            "turns": 3,
            "tool_executions": 2,
            "stdout_bytes": 1200,
            "stderr_bytes": 0,
            "max_turns": 8,
            "max_stdout_bytes": 16 * 1024 * 1024,
            "max_stderr_bytes": 524288,
            "timing": "monotonic",
            "usage_reported_trusted": False,
            "usage_matches_reported_stats": True,
        }
    else:
        row["ttft_visible_ms"] = elapsed_ms / 2
        row["stream_stats"] = {"last_visible_ms": round(elapsed_ms * 0.8, 3)}
    return row


def _serve_session(cell_name: str, variant: str, round_index: int, task_ids: list[str]) -> dict:
    return {
        "session_id": f"{cell_name}-round{round_index}-{variant}",
        "variant": variant,
        "surface": "serve",
        "round": round_index,
        "task_ids": list(task_ids),
        "startup_ms": 12.5,
        "warmup": {
            "elapsed_ms": 250.0,
            "status": "ok",
            "timeout_s": 60,
            "error": None,
        },
        "error": None,
        "stderr_bytes": 0,
        "stderr_excerpt": None,
    }


def _receipt(family: str) -> dict:
    task = generate_task(4242, 0, family=family)
    public = task.public_dict()
    public["generation_seed"] = public.pop("seed")
    public["request_seed"] = seed_for_index(42, task.index)
    public["seed"] = public["request_seed"]
    manifest = _manifest(family)
    baseline = _episode(task, family, "baseline", 100.0)
    candidate = _episode(task, family, "candidate", 50.0)
    comparison = compare_cell(
        baseline_eps=[baseline],
        candidate_eps=[candidate],
        task_public=[public],
        quality_margin_tasks=0,
        speedup_threshold_pct=0.0,
    )
    overall = overall_verdict({"dedicated": comparison})
    cell_meta = manifest["cells"][0]
    receipt = {
        "schema_version": SCHEMA_VERSION,
        "kind": KIND_OFFICIAL,
        "official": True,
        "evaluator_version": EVALUATOR_VERSION,
        "timestamp_utc": "2026-01-01T00:00:00+00:00",
        "verdict": overall["verdict"],
        "overall": overall,
        "status": "pass",
        "manifest": manifest,
        "suite": {
            "name": CANONICAL[family],
            "suite_seed": 4242,
            "task_count": 1,
            "families": [family],
            "tasks": [public],
        },
        "qualification": {
            "all_qualified": True,
            "tasks": [_qualification_row(task, family)],
        },
        "provenance": {
            "timestamp_utc": "2026-01-01T00:00:00+00:00",
            "evaluator_version": EVALUATOR_VERSION,
            "surface": "serve",
            "cells": [dict(cell_meta)],
            "sampling": {
                "temperature": 0.7,
                "top_p": 0.95,
                "top_k": 40,
                "min_p": 0.05,
                "max_tokens": 1024,
                "seed_base": 42,
                "stop": [],
            },
            "policy": {
                "timeout_s": 30.0,
                "max_output_bytes": 262144,
                "server_startup_timeout_s": 60.0,
                "serve_tasks_per_round": None,
            },
            "baseline_binary": {
                "sha256": "b" * 64,
                "expected_sha256": "b" * 64,
                "matches_expected_sha256": True,
            },
            "candidate_binary": {"sha256": "e" * 64},
            "checkpoint": {
                "path": "/fixtures/inkwell-official/model",
                "sha256": "a" * 64,
                "expected_sha256": "a" * 64,
                "matches_expected_sha256": True,
            },
        },
        "trust": {
            "manifest_path": "/inkwell-trust/manifest.json",
            "manifest_sha256": "c" * 64,
            "anchor_path": "/inkwell-trust/anchor.json",
            "anchor_sha256": "d" * 64,
            "grader_files_verified": True,
            "baseline_binary_sha256_expected": "b" * 64,
            "baseline_binary_sha256_actual": "b" * 64,
            "candidate_binary_sha256": "e" * 64,
            "checkpoint_sha256_expected": "a" * 64,
            "checkpoint_sha256_actual": "a" * 64,
        },
        "certification": {
            "protocol_valid": True,
            "trust_anchor_verified": True,
            "manifest_independent_of_candidate": True,
            "manifest_path": "/inkwell-trust/manifest.json",
            "manifest_sha256": "c" * 64,
            "anchor_path": "/inkwell-trust/anchor.json",
            "anchor_sha256": "d" * 64,
            "not_certified": ["fixture"],
            "official": True,
        },
        "cells": {
            "dedicated": {
                "cell": dict(cell_meta),
                "surface": "serve",
                "episodes": {"baseline": [baseline], "candidate": [candidate]},
                "sessions": {
                    "baseline": [_serve_session("dedicated", "baseline", 0, [task.id])],
                    "candidate": [_serve_session("dedicated", "candidate", 0, [task.id])],
                },
                "order": [],
                "alternating_order": True,
                "comparison": comparison,
            }
        },
        "artifacts_dir": None,
    }
    return receipt


def _timed_task(task_id: str, family: str, seed: int = 42) -> dict:
    return {"id": task_id, "family": family, "request_seed": seed}


def _timed_episode(
    task: dict, variant: str, elapsed_ms: float, ttft_ms: float | None,
    last_visible_ms: float | None, *, resolved: bool = True, error: dict | None = None,
) -> dict:
    return {
        "variant": variant,
        "task_id": task["id"],
        "seed": task["request_seed"],
        "resolved": resolved,
        "elapsed_ms": elapsed_ms,
        "ttft_visible_ms": ttft_ms,
        "stream_stats": {"last_visible_ms": last_visible_ms},
        "error": error,
        "finish_reason": "stop",
    }


class SuiteNameTests(unittest.TestCase):
    def test_canonical_and_legacy_suite_identities(self):
        self.assertEqual(get_suite_name(["pi_html"]), "pi-html-v1")
        self.assertEqual(get_suite_name(["decode"]), "decode-turn-v1")
        self.assertEqual(get_suite_name(["prefill"]), "prefill-turn-v1")
        self.assertEqual(get_suite_name(["filter_state"]), "html-edit-v1")
        self.assertEqual(
            get_suite_name(["filter_state", "form_validation", "accordion_nav"]),
            "html-edit-v1",
        )

    def test_rejects_pooling_and_invalid_family_lists(self):
        for families in (
            ["pi_html", "decode"],
            ["pi_html", "filter_state"],
            ["decode", "prefill"],
            ["pi_html", "pi_html"],
            [],
            ["unknown"],
            "pi_html",
        ):
            with self.subTest(families=families):
                with self.assertRaises(ValueError):
                    get_suite_name(families)


class CanonicalManifestTests(unittest.TestCase):
    def _validate(self, manifest):
        return validate_manifest(
            manifest,
            Path("/inkwell-trust/manifest.json"),
            Path("/inkwell-candidate"),
        )

    def test_accepts_valid_canonical_manifests_with_matching_fresh_split(self):
        for family, suite_name in CANONICAL.items():
            with self.subTest(family=family):
                manifest = _manifest(family)
                self._validate(manifest)
                self.assertEqual(manifest["suite"]["name"], suite_name)
                with_fresh = copy.deepcopy(manifest)
                with_fresh["fresh_split"] = {
                    "enabled": True,
                    "task_count": 2,
                    "families": [family],
                    "seed_source": "cryptographic",
                }
                self._validate(with_fresh)
                spec = fresh_split_from_manifest(with_fresh)
                self.assertEqual(spec.families, (family,))
                disabled = copy.deepcopy(with_fresh)
                disabled["fresh_split"]["enabled"] = False
                self._validate(disabled)
                self.assertIsNone(fresh_split_from_manifest(disabled))

    def test_rejects_wrong_suite_family_and_pooling(self):
        for family in CANONICAL:
            manifest = _manifest(family)
            manifest["suite"]["families"] = ["decode" if family != "decode" else "prefill"]
            with self.subTest(family=family):
                with self.assertRaises(TrustError):
                    self._validate(manifest)
            manifest = _manifest(family)
            manifest["suite"]["families"].append("filter_state")
            with self.subTest(family=family, mixed=True):
                with self.assertRaises(TrustError):
                    self._validate(manifest)
        legacy = _manifest("pi_html")
        legacy["suite"] = {
            "name": "html-edit-v1",
            "suite_seed": 4242,
            "task_count": 1,
            "families": ["filter_state", "pi_html"],
        }
        with self.assertRaises(TrustError):
            self._validate(legacy)

    def test_canonical_requires_serve_zero_margin_and_no_stop(self):
        base = _manifest("decode")
        for label, mutate in (
            ("surface", lambda m: m.__setitem__("surface", "run")),
            ("margin", lambda m: m["policy"].__setitem__("quality_margin_tasks", 1)),
            ("stop", lambda m: m["sampling"].__setitem__("stop", ["</html>"])),
        ):
            manifest = copy.deepcopy(base)
            mutate(manifest)
            with self.subTest(label=label):
                with self.assertRaises(TrustError):
                    self._validate(manifest)

    def test_fresh_split_must_use_same_single_family(self):
        manifest = _manifest("pi_html")
        manifest["fresh_split"] = {
            "enabled": True,
            "task_count": 1,
            "families": ["decode"],
            "seed_source": "cryptographic",
        }
        with self.assertRaises(TrustError):
            self._validate(manifest)
        manifest["fresh_split"]["families"] = ["pi_html", "decode"]
        with self.assertRaises(TrustError):
            self._validate(manifest)

    def test_legacy_fresh_split_cannot_pool_canonical_families(self):
        manifest = _manifest("decode")
        manifest["suite"] = {
            "name": "html-edit-v1",
            "suite_seed": 4242,
            "task_count": 1,
            "families": ["filter_state"],
        }
        manifest["fresh_split"] = {
            "enabled": True,
            "task_count": 1,
            "families": ["decode"],
            "seed_source": "cryptographic",
        }
        with self.assertRaises(TrustError):
            self._validate(manifest)


class CanonicalReceiptTests(unittest.TestCase):
    def test_valid_canonical_receipts_for_each_family(self):
        for family in CANONICAL:
            with self.subTest(family=family):
                receipt = _receipt(family)
                self.assertEqual(receipt_schema_errors(receipt), [])
                metrics = receipt["cells"]["dedicated"]["comparison"]["metrics"]
                if family in ("decode", "prefill"):
                    self.assertEqual(
                        metrics["workload_timing"],
                        {
                            "family": family,
                            "metric": (
                                "visible_decode_ms" if family == "decode" else "ttft_visible_ms"
                            ),
                            "jointly_resolved_tasks": 1,
                            "baseline_median_ms": 30.0 if family == "decode" else 50.0,
                            "candidate_median_ms": 15.0 if family == "decode" else 25.0,
                            "paired_delta_pct": -50.0,
                            "tasks": [receipt["suite"]["tasks"][0]["id"]],
                        },
                    )
                    self.assertEqual(metrics["decision_cost_delta_pct"], -50.0)
                    self.assertEqual(metrics["decision_workload_delta_pct"], -50.0)
                    self.assertEqual(metrics["decision_delta_pct"], -50.0)
                else:
                    self.assertNotIn("workload_timing", metrics)
                    self.assertNotIn("decision_workload_delta_pct", metrics)
                    self.assertNotIn("decision_delta_pct", metrics)

    def test_canonical_stats_accept_legacy_absent_and_honest_cache_accounting(self):
        for family in ("decode", "prefill"):
            with self.subTest(family=family):
                receipt = _receipt(family)
                self.assertEqual(receipt_schema_errors(receipt), [])
                for variant in ("baseline", "candidate"):
                    report = receipt["cells"]["dedicated"]["episodes"][variant][0][
                        "candidate_reported_stats"
                    ]
                    report["cached_prompt_tokens"] = 0
                self.assertEqual(receipt_schema_errors(receipt), [])
        receipt = _receipt("pi_html")
        for variant in ("baseline", "candidate"):
            for turn, (prefilled, cached) in zip(
                receipt["cells"]["dedicated"]["episodes"][variant][0]["wire_turns"],
                ((10, 0), (10, 10), (12, 18)),
                strict=True,
            ):
                turn["candidate_reported_stats"].update(
                    {"prefilled_tokens": prefilled, "cached_prompt_tokens": cached}
                )
        self.assertEqual(receipt_schema_errors(receipt), [])

    def test_canonical_text_stats_reject_cache_fraud_and_bad_types(self):
        def set_report(updates):
            def mutate(receipt):
                report = receipt["cells"]["dedicated"]["episodes"]["candidate"][0][
                    "candidate_reported_stats"
                ]
                report.update(updates)
            return mutate

        mutations = {
            "cached_balanced_nonzero": set_report(
                {"prefilled_tokens": 25, "cached_prompt_tokens": 5}),
            "cached_without_prefill_adjust": set_report({"cached_prompt_tokens": 5}),
            "legacy_partial_prefill": set_report({"prefilled_tokens": 29}),
            "cached_negative": set_report({"cached_prompt_tokens": -1}),
            "cached_bool": set_report({"cached_prompt_tokens": True}),
            "cached_float": set_report({"cached_prompt_tokens": 0.0}),
            "cached_string": set_report({"cached_prompt_tokens": "0"}),
            "cached_null": set_report({"cached_prompt_tokens": None}),
            "prefilled_bool": set_report({"prefilled_tokens": True}),
            "prefilled_float": set_report({"prefilled_tokens": 30.0}),
            "prefilled_negative": set_report({"prefilled_tokens": -1}),
            "prompt_zero": set_report({"prompt_tokens": 0, "prefilled_tokens": 0}),
        }
        for family in ("decode", "prefill"):
            for label, mutate in mutations.items():
                receipt = _receipt(family)
                mutate(receipt)
                with self.subTest(family=family, label=label):
                    errors = receipt_schema_errors(receipt)
                    self.assertTrue(
                        any("resolved without complete episode evidence" in error for error in errors),
                        (family, label, errors),
                    )

    def test_text_qualification_requires_text_probes(self):
        for family in ("decode", "prefill"):
            with self.subTest(family=family):
                receipt = _receipt(family)
                row = receipt["qualification"]["tasks"][0]
                row["text_probes"]["repetition"] = False
                errors = receipt_schema_errors(receipt)
                self.assertTrue(any("text_probes" in error for error in errors), errors)
                row.pop("text_probes")
                errors = receipt_schema_errors(receipt)
                self.assertTrue(any("text_probes" in error for error in errors), errors)

    def test_code_qualification_requires_stub_and_buggy_probes(self):
        for name in ("stub", "buggy"):
            with self.subTest(probe=name):
                receipt = _receipt("decode")
                receipt["qualification"]["tasks"][0]["text_probes"].pop(name)
                errors = receipt_schema_errors(receipt)
                self.assertTrue(any("text_probes" in error and name in error for error in errors), errors)

    def test_pi_qualification_requires_viewports_and_browser_checks(self):
        receipt = _receipt("pi_html")
        row = receipt["qualification"]["tasks"][0]
        row["viewports"] = []
        errors = receipt_schema_errors(receipt)
        self.assertTrue(any(".viewports" in error for error in errors), errors)
        receipt = _receipt("pi_html")
        row = receipt["qualification"]["tasks"][0]
        row["reference"]["check_count"] = 0
        errors = receipt_schema_errors(receipt)
        self.assertTrue(any("reference qualification evidence" in error for error in errors), errors)

    def test_pi_episode_requires_multiturn_aggregate_and_agent_proof(self):
        for field in ("wire_turns", "agent_proof", "usage_reported"):
            receipt = _receipt("pi_html")
            for variant in ("baseline", "candidate"):
                row = receipt["cells"]["dedicated"]["episodes"][variant][0]
                row.pop(field)
            with self.subTest(field=field):
                errors = receipt_schema_errors(receipt)
                self.assertTrue(
                    any("resolved without complete episode evidence" in error for error in errors),
                    errors,
                )
        receipt = _receipt("pi_html")
        row = receipt["cells"]["dedicated"]["episodes"]["candidate"][0]
        row["wire_turns"] = row["wire_turns"][:2]
        errors = receipt_schema_errors(receipt)
        self.assertTrue(any("resolved without complete episode evidence" in error for error in errors), errors)

    def test_pi_episode_accepts_exact_native_runner_shape(self):
        receipt = _receipt("pi_html")
        for variant in ("baseline", "candidate"):
            row = receipt["cells"]["dedicated"]["episodes"][variant][0]
            self.assertEqual(len(row["wire_turns"]), 3)
            self.assertEqual(
                [turn["response"]["finish_reason"] for turn in row["wire_turns"]],
                ["tool_calls", "tool_calls", "stop"],
            )
            self.assertEqual(row["agent_proof"]["version"], "1.10.0")
            self.assertEqual(
                [tool["toolName"] for tool in row["agent_proof"]["tools"]],
                ["read", "edit"],
            )
            self.assertEqual(row["finish_reason"], "stop")
            self.assertNotIn("completion_tokens", row)
        self.assertEqual(receipt_schema_errors(receipt), [])

    def test_pi_episode_rejects_aliases_and_forged_native_evidence(self):
        def terminal_false(r):
            r["wire_turns"][2]["response"]["terminal_ok"] = False

        def finish_sequence(r):
            r["wire_turns"][0]["response"]["finish_reason"] = "stop"

        def usage_mismatch_stats(r):
            usage = r["wire_turns"][1]["response"]["usage"]
            usage["completion_tokens"] += 1
            usage["total_tokens"] += 1

        def top_provenance_mismatch(r):
            r["request_provenance"] = {**r["request_provenance"], "surface": "run"}

        cases = {
            "wire_turns_alias": lambda r: r.__setitem__("turns", r.pop("wire_turns")),
            "wire_turns_count": lambda r: r["wire_turns"].pop(),
            "request_alias": lambda r: r["wire_turns"][0].__setitem__(
                "request_evidence", r["wire_turns"][0].pop("request")
            ),
            "wire_record_extra": lambda r: r["wire_turns"][1].__setitem__("extra", 1),
            "wire_record_missing_errors": lambda r: r["wire_turns"][1].pop("errors"),
            "wire_index": lambda r: r["wire_turns"][1].__setitem__("index", 9),
            "wire_path": lambda r: r["wire_turns"][1].__setitem__("path", "/v1/completions"),
            "wire_errors": lambda r: r["wire_turns"][1].__setitem__("errors", [{"category": "x"}]),
            "request_bytes": lambda r: r["wire_turns"][1].__setitem__(
                "request_bytes", r["wire_turns"][1]["request_bytes"] + 1
            ),
            "request_seed": lambda r: r["wire_turns"][0]["request"].__setitem__("seed", 43),
            "request_cap_value": lambda r: r["wire_turns"][0]["request"].__setitem__("cap_value", 512),
            "request_cap_field": lambda r: r["wire_turns"][0]["request"].__setitem__(
                "cap_field", "max_output_tokens"
            ),
            "request_cap_missing": lambda r: r["wire_turns"][0]["request"].pop("cap_field"),
            "request_reasoning": lambda r: r["wire_turns"][0]["request"].__setitem__(
                "reasoning_effort", "high"
            ),
            "request_sampling": lambda r: r["wire_turns"][0]["request"].__setitem__(
                "sampling_overrides", ["temperature"]
            ),
            "request_stream": lambda r: r["wire_turns"][0]["request"].__setitem__("stream", False),
            "request_roles": lambda r: r["wire_turns"][0]["request"].__setitem__("roles", ["user"]),
            "request_replay_missing": lambda r: r["wire_turns"][2]["request"]["assistant_tool_calls"].pop(),
            "request_replay_mismatched_id": lambda r: r["wire_turns"][2]["request"]["tool_call_associations"][1].__setitem__(
                "tool_call_id", "other_call"
            ),
            "request_tools": lambda r: r["wire_turns"][0]["request"].__setitem__(
                "tool_names", ["read", "bash"]
            ),
            "response_status": lambda r: r["wire_turns"][1]["response"].__setitem__("status", 500),
            "response_content_type": lambda r: r["wire_turns"][1]["response"].__setitem__(
                "content_type", "application/json"
            ),
            "response_elapsed_missing": lambda r: r["wire_turns"][0]["response"].pop("elapsed_ms"),
            "response_elapsed_bool": lambda r: r["wire_turns"][0]["response"].__setitem__(
                "elapsed_ms", True
            ),
            "response_elapsed_zero": lambda r: r["wire_turns"][0]["response"].__setitem__(
                "elapsed_ms", 0.0
            ),
            "response_elapsed_nonfinite": lambda r: r["wire_turns"][1]["response"].__setitem__(
                "elapsed_ms", float("nan")
            ),
            "response_ttft_key_missing": lambda r: r["wire_turns"][1]["response"].pop(
                "ttft_visible_ms"
            ),
            "response_last_key_missing": lambda r: r["wire_turns"][1]["response"].pop(
                "last_visible_ms"
            ),
            "response_tool_ttft_type": lambda r: r["wire_turns"][0]["response"].__setitem__(
                "ttft_visible_ms", "10"
            ),
            "response_tool_ttft_half_present": lambda r: r["wire_turns"][0]["response"].__setitem__(
                "ttft_visible_ms", 10.0
            ),
            "response_tool_ttft_after_last": lambda r: (
                r["wire_turns"][0]["response"].__setitem__("ttft_visible_ms", 50.0),
                r["wire_turns"][0]["response"].__setitem__("last_visible_ms", 40.0),
            ),
            "response_final_ttft_missing": lambda r: r["wire_turns"][2]["response"].__setitem__(
                "ttft_visible_ms", None
            ),
            "response_final_last_missing": lambda r: r["wire_turns"][2]["response"].__setitem__(
                "last_visible_ms", None
            ),
            "response_final_ttft_bool": lambda r: r["wire_turns"][2]["response"].__setitem__(
                "ttft_visible_ms", True
            ),
            "response_final_ttft_zero": lambda r: r["wire_turns"][2]["response"].__setitem__(
                "ttft_visible_ms", 0.0
            ),
            "response_final_ttft_after_last": lambda r: r["wire_turns"][2]["response"].__setitem__(
                "ttft_visible_ms", 300.0
            ),
            "response_final_last_after_elapsed": lambda r: r["wire_turns"][2]["response"].__setitem__(
                "last_visible_ms", 600.0
            ),
            "response_final_elapsed_before_last": lambda r: r["wire_turns"][2]["response"].__setitem__(
                "elapsed_ms", 200.0
            ),
            "response_done": lambda r: r["wire_turns"][1]["response"].__setitem__("done_sentinel", False),
            "response_terminal": terminal_false,
            "response_error_key": lambda r: r["wire_turns"][1]["response"].__setitem__(
                "error", {"category": "stream_error"}
            ),
            "response_finish_sequence": finish_sequence,
            "response_empty_final": lambda r: r["wire_turns"][2]["response"].__setitem__("content_bytes", 0),
            "response_call_mismatched_id": lambda r: r["wire_turns"][0]["response"]["tool_calls"][0].__setitem__(
                "id", "other_call"
            ),
            "response_usage_stats_mismatch": usage_mismatch_stats,
            "stats_missing": lambda r: r["wire_turns"][1].pop("candidate_reported_stats"),
            "stats_trusted": lambda r: r["wire_turns"][1]["candidate_reported_stats"].__setitem__(
                "trusted", True
            ),
            "stats_finish": lambda r: r["wire_turns"][1]["candidate_reported_stats"].__setitem__(
                "finish_reason", "tool_calls"
            ),
            "stats_prompt": lambda r: r["wire_turns"][1]["candidate_reported_stats"].__setitem__(
                "prompt_tokens", 0
            ),
            "cached_prompt": lambda r: r["wire_turns"][1]["candidate_reported_stats"].__setitem__(
                "prefilled_tokens", 10
            ),
            "cached_first_turn": lambda r: r["wire_turns"][0]["candidate_reported_stats"].update(
                {"prefilled_tokens": 5, "cached_prompt_tokens": 5}
            ),
            "cached_continuation_sum": lambda r: r["wire_turns"][1][
                "candidate_reported_stats"
            ].__setitem__("cached_prompt_tokens", 5),
            "cached_over_previous_prompt": lambda r: r["wire_turns"][1][
                "candidate_reported_stats"
            ].update({"prefilled_tokens": 9, "cached_prompt_tokens": 11}),
            "cached_third_over_previous_prompt": lambda r: r["wire_turns"][2][
                "candidate_reported_stats"
            ].update({"prefilled_tokens": 9, "cached_prompt_tokens": 21}),
            "cached_bool": lambda r: r["wire_turns"][1]["candidate_reported_stats"].__setitem__(
                "cached_prompt_tokens", True
            ),
            "cached_float": lambda r: r["wire_turns"][1]["candidate_reported_stats"].__setitem__(
                "cached_prompt_tokens", 0.0
            ),
            "cached_string": lambda r: r["wire_turns"][1]["candidate_reported_stats"].__setitem__(
                "cached_prompt_tokens", "0"
            ),
            "cached_null": lambda r: r["wire_turns"][1]["candidate_reported_stats"].__setitem__(
                "cached_prompt_tokens", None
            ),
            "cached_negative": lambda r: r["wire_turns"][1]["candidate_reported_stats"].update(
                {"prefilled_tokens": 21, "cached_prompt_tokens": -1}
            ),
            "stats_extra_field": lambda r: r["wire_turns"][1]["candidate_reported_stats"].__setitem__(
                "extra", 1
            ),
            "aggregate_usage_missing": lambda r: r.pop("usage_reported"),
            "aggregate_usage_mismatch": lambda r: r["usage_reported"].__setitem__(
                "completion_tokens", r["usage_reported"]["completion_tokens"] + 1
            ),
            "aggregate_usage_extra": lambda r: r["usage_reported"].__setitem__("extra", 1),
            "final_finish_tool_calls": lambda r: r.__setitem__("finish_reason", "tool_calls"),
            "final_finish_length": lambda r: r.__setitem__("finish_reason", "length"),
            "agent_proof_missing": lambda r: r.pop("agent_proof"),
            "agent_proof_extra": lambda r: r["agent_proof"].__setitem__("isolated", True),
            "agent_proof_version": lambda r: r["agent_proof"].__setitem__("version", "1.9.0"),
            "agent_proof_tools_order": lambda r: r["agent_proof"]["tools"].reverse(),
            "agent_proof_tool_error": lambda r: r["agent_proof"]["tools"][0].__setitem__(
                "isError", True
            ),
            "agent_proof_tool_missing_id": lambda r: r["agent_proof"]["tools"][0].pop("toolCallId"),
            "agent_proof_other_file": lambda r: r["agent_proof"]["tools"][0]["args"].__setitem__(
                "path", "/workspace/other.html"
            ),
            "agent_proof_multiple_edits": lambda r: r["agent_proof"]["tools"][1]["args"].__setitem__("edit_count", 2),
            "agent_proof_tool_duplicate_id": lambda r: r["agent_proof"]["tools"][1].__setitem__(
                "toolCallId", r["agent_proof"]["tools"][0]["toolCallId"]
            ),
            "provenance_missing": lambda r: r["wire_turns"][1].pop("request_provenance"),
            "provenance_seed": lambda r: r["wire_turns"][1]["request_provenance"]["sampling"][
                "resolved"
            ].__setitem__("seed", 43),
            "provenance_surface": lambda r: r["wire_turns"][1]["request_provenance"].__setitem__(
                "surface", "run"
            ),
            "provenance_trusted": lambda r: r["wire_turns"][1]["request_provenance"].__setitem__(
                "trusted", True
            ),
            "provenance_model_path": lambda r: r["wire_turns"][1]["request_provenance"][
                "backend"
            ].__setitem__("model_path", "/inkwell-model/other"),
            "provenance_effort": lambda r: r["wire_turns"][1]["request_provenance"].__setitem__(
                "effort", 0.5
            ),
            "provenance_origin": lambda r: r["wire_turns"][1]["request_provenance"]["sampling"][
                "provenance"
            ]["fields"][0].__setitem__("source", "user_config"),
            "provenance_origins_count": lambda r: r["wire_turns"][1]["request_provenance"][
                "sampling"
            ]["provenance"]["fields"].pop(),
            "top_provenance_mismatch": top_provenance_mismatch,
        }
        for label, mutate in cases.items():
            receipt = _receipt("pi_html")
            mutate(receipt["cells"]["dedicated"]["episodes"]["candidate"][0])
            with self.subTest(label=label):
                errors = receipt_schema_errors(receipt)
                self.assertTrue(
                    any("resolved without complete episode evidence" in error for error in errors),
                    (label, errors),
                )

    def test_text_episode_keeps_existing_serve_evidence_requirements(self):
        receipt = _receipt("prefill")
        row = receipt["cells"]["dedicated"]["episodes"]["candidate"][0]
        row.pop("request_provenance")
        errors = receipt_schema_errors(receipt)
        self.assertTrue(any("resolved without complete episode evidence" in error for error in errors), errors)
        receipt = _receipt("prefill")
        row = receipt["cells"]["dedicated"]["episodes"]["candidate"][0]
        row["artifact_sha256"] = None
        errors = receipt_schema_errors(receipt)
        self.assertTrue(any("resolved without complete episode evidence" in error for error in errors), errors)

    def test_canonical_text_episode_requires_monotonic_external_timing(self):
        for family in ("decode", "prefill"):
            def missing_ttft(r):
                r.pop("ttft_visible_ms")

            def zero_ttft(r):
                r["ttft_visible_ms"] = 0.0

            def bool_ttft(r):
                r["ttft_visible_ms"] = True

            def ttft_after_last(r):
                r["ttft_visible_ms"] = r["stream_stats"]["last_visible_ms"] + 1.0

            def last_after_elapsed(r):
                r["stream_stats"]["last_visible_ms"] = r["elapsed_ms"] + 1.0

            def missing_last(r):
                r["stream_stats"].pop("last_visible_ms")

            def nonfinite_last(r):
                r["stream_stats"]["last_visible_ms"] = float("nan")

            def stats_not_object(r):
                r["stream_stats"] = []

            mutations = {
                "missing_ttft": missing_ttft,
                "zero_ttft": zero_ttft,
                "bool_ttft": bool_ttft,
                "ttft_after_last": ttft_after_last,
                "last_after_elapsed": last_after_elapsed,
                "missing_last": missing_last,
                "nonfinite_last": nonfinite_last,
                "stats_not_object": stats_not_object,
            }
            for label, mutate in mutations.items():
                receipt = _receipt(family)
                mutate(receipt["cells"]["dedicated"]["episodes"]["candidate"][0])
                with self.subTest(family=family, label=label):
                    errors = receipt_schema_errors(receipt)
                    self.assertTrue(
                        any("resolved without complete episode evidence" in error for error in errors),
                        (family, label, errors),
                    )

    def test_workload_timing_uses_phase_specific_external_metrics(self):
        decode_task = _timed_task("task-0", "decode")
        decode_comp = compare_cell(
            baseline_eps=[_timed_episode(decode_task, "baseline", 200.0, 50.0, 150.0)],
            candidate_eps=[_timed_episode(decode_task, "candidate", 80.0, 40.0, 70.0)],
            task_public=[decode_task],
            quality_margin_tasks=0,
            speedup_threshold_pct=0.0,
        )
        self.assertEqual(decode_comp["verdict"], "ACCEPT (SPEEDUP)")
        decode_metrics = decode_comp["metrics"]
        self.assertEqual(
            decode_metrics["workload_timing"],
            {
                "family": "decode",
                "metric": "visible_decode_ms",
                "jointly_resolved_tasks": 1,
                "baseline_median_ms": 100.0,
                "candidate_median_ms": 30.0,
                "paired_delta_pct": -70.0,
                "tasks": ["task-0"],
            },
        )
        self.assertEqual(decode_metrics["decision_cost_delta_pct"], -60.0)
        self.assertEqual(decode_metrics["decision_workload_delta_pct"], -70.0)
        self.assertEqual(decode_metrics["decision_delta_pct"], -60.0)

        prefill_task = _timed_task("task-0", "prefill")
        prefill_comp = compare_cell(
            baseline_eps=[_timed_episode(prefill_task, "baseline", 200.0, 100.0, 180.0)],
            candidate_eps=[_timed_episode(prefill_task, "candidate", 150.0, 50.0, 120.0)],
            task_public=[prefill_task],
            quality_margin_tasks=0,
            speedup_threshold_pct=0.0,
        )
        self.assertEqual(prefill_comp["verdict"], "ACCEPT (SPEEDUP)")
        prefill_metrics = prefill_comp["metrics"]
        self.assertEqual(prefill_metrics["workload_timing"]["metric"], "ttft_visible_ms")
        self.assertEqual(prefill_metrics["workload_timing"]["baseline_median_ms"], 100.0)
        self.assertEqual(prefill_metrics["workload_timing"]["candidate_median_ms"], 50.0)
        self.assertEqual(prefill_metrics["workload_timing"]["paired_delta_pct"], -50.0)
        self.assertEqual(prefill_metrics["decision_cost_delta_pct"], -25.0)
        self.assertEqual(prefill_metrics["decision_workload_delta_pct"], -50.0)
        self.assertEqual(prefill_metrics["decision_delta_pct"], -25.0)

    def test_unrelated_phase_gain_does_not_win_canonical_decision(self):
        # Decode workload: prefill gets faster while the visible decode window is unchanged.
        decode_task = _timed_task("task-0", "decode")
        decode_comp = compare_cell(
            baseline_eps=[_timed_episode(decode_task, "baseline", 200.0, 100.0, 180.0)],
            candidate_eps=[_timed_episode(decode_task, "candidate", 100.0, 10.0, 90.0)],
            task_public=[decode_task],
            quality_margin_tasks=0,
            speedup_threshold_pct=0.0,
        )
        self.assertEqual(decode_comp["metrics"]["workload_timing"]["paired_delta_pct"], 0.0)
        self.assertEqual(decode_comp["metrics"]["decision_cost_delta_pct"], -50.0)
        self.assertEqual(decode_comp["metrics"]["decision_delta_pct"], 0.0)
        self.assertEqual(decode_comp["verdict"], "ACCEPT (NEUTRAL)")

        # Prefill workload: decode gets faster while external TTFT is unchanged.
        prefill_task = _timed_task("task-0", "prefill")
        prefill_comp = compare_cell(
            baseline_eps=[_timed_episode(prefill_task, "baseline", 200.0, 100.0, 190.0)],
            candidate_eps=[_timed_episode(prefill_task, "candidate", 150.0, 100.0, 140.0)],
            task_public=[prefill_task],
            quality_margin_tasks=0,
            speedup_threshold_pct=0.0,
        )
        self.assertEqual(prefill_comp["metrics"]["workload_timing"]["paired_delta_pct"], 0.0)
        self.assertEqual(prefill_comp["metrics"]["decision_cost_delta_pct"], -25.0)
        self.assertEqual(prefill_comp["metrics"]["decision_delta_pct"], 0.0)
        self.assertEqual(prefill_comp["verdict"], "ACCEPT (NEUTRAL)")

        # The targeted phase must clear the threshold even when E2E is faster.
        threshold_task = _timed_task("task-0", "decode")
        threshold_comp = compare_cell(
            baseline_eps=[_timed_episode(threshold_task, "baseline", 200.0, 50.0, 150.0)],
            candidate_eps=[_timed_episode(threshold_task, "candidate", 150.0, 40.0, 136.0)],
            task_public=[threshold_task],
            quality_margin_tasks=0,
            speedup_threshold_pct=5.0,
        )
        self.assertEqual(threshold_comp["metrics"]["workload_timing"]["paired_delta_pct"], -4.0)
        self.assertEqual(threshold_comp["metrics"]["decision_delta_pct"], -4.0)
        self.assertEqual(threshold_comp["verdict"], "ACCEPT (NEUTRAL)")

    def test_buffered_decode_cannot_claim_a_zero_duration_speedup(self):
        task = _timed_task("task-0", "decode")
        comp = compare_cell(
            baseline_eps=[_timed_episode(task, "baseline", 200.0, 50.0, 150.0)],
            candidate_eps=[_timed_episode(task, "candidate", 90.0, 80.0, 80.0)],
            task_public=[task], quality_margin_tasks=0, speedup_threshold_pct=0.0,
        )
        self.assertEqual(comp["verdict"], "REJECT (NO_METRIC)")

    def test_workload_decision_keeps_e2e_regression_guard(self):
        task = _timed_task("task-0", "decode")
        comp = compare_cell(
            baseline_eps=[_timed_episode(task, "baseline", 200.0, 50.0, 150.0)],
            candidate_eps=[_timed_episode(task, "candidate", 210.0, 130.0, 180.0)],
            task_public=[task],
            quality_margin_tasks=0,
            speedup_threshold_pct=0.0,
        )
        self.assertEqual(comp["metrics"]["workload_timing"]["paired_delta_pct"], -50.0)
        self.assertEqual(comp["metrics"]["decision_cost_delta_pct"], 5.0)
        self.assertEqual(comp["metrics"]["decision_delta_pct"], 5.0)
        self.assertEqual(comp["verdict"], "REJECT (REGRESSION)")

    def test_workload_timing_only_jointly_resolved_rows_and_fake_fast_failures(self):
        task0 = _timed_task("task-0", "decode", 42)
        task1 = _timed_task("task-1", "decode", 43)
        joint_comp = compare_cell(
            baseline_eps=[
                _timed_episode(task0, "baseline", 200.0, 50.0, 150.0),
                _timed_episode(
                    task1, "baseline", 500.0, None, None, resolved=False,
                    error={"category": "timeout"},
                ),
            ],
            candidate_eps=[
                _timed_episode(task0, "candidate", 200.0, 50.0, 150.0),
                _timed_episode(task1, "candidate", 10.0, 5.0, 8.0),
            ],
            task_public=[task0, task1],
            quality_margin_tasks=0,
            speedup_threshold_pct=0.0,
        )
        self.assertEqual(joint_comp["metrics"]["workload_timing"]["tasks"], ["task-0"])
        self.assertEqual(joint_comp["metrics"]["workload_timing"]["jointly_resolved_tasks"], 1)
        self.assertEqual(joint_comp["metrics"]["workload_timing"]["paired_delta_pct"], 0.0)
        self.assertEqual(joint_comp["metrics"]["decision_cost_delta_pct"], -85.0)
        self.assertEqual(joint_comp["metrics"]["decision_delta_pct"], 0.0)
        self.assertEqual(joint_comp["verdict"], "ACCEPT (NEUTRAL)")

        fast_fail_comp = compare_cell(
            baseline_eps=[
                _timed_episode(task0, "baseline", 200.0, 50.0, 150.0),
                _timed_episode(
                    task1, "baseline", 500.0, None, None, resolved=False,
                    error={"category": "timeout"},
                ),
            ],
            candidate_eps=[
                _timed_episode(task0, "candidate", 200.0, 50.0, 150.0),
                _timed_episode(
                    task1, "candidate", 5.0, None, None, resolved=False,
                    error={"category": "timeout"},
                ),
            ],
            task_public=[task0, task1],
            quality_margin_tasks=0,
            speedup_threshold_pct=0.0,
        )
        self.assertEqual(fast_fail_comp["metrics"]["decision_cost_delta_pct"], 0.0)
        self.assertEqual(fast_fail_comp["metrics"]["workload_timing"]["paired_delta_pct"], 0.0)
        self.assertEqual(fast_fail_comp["metrics"]["decision_delta_pct"], 0.0)
        self.assertEqual(fast_fail_comp["verdict"], "ACCEPT (NEUTRAL)")

    def test_pi_decision_uses_existing_elapsed_without_workload_timing(self):
        task = _timed_task("task-0", "pi_html")
        base = {
            "task_id": "task-0", "seed": 42, "resolved": True, "elapsed_ms": 200.0,
            "error": None, "finish_reason": "stop",
        }
        cand = {
            "task_id": "task-0", "seed": 42, "resolved": True, "elapsed_ms": 100.0,
            "error": None, "finish_reason": "stop",
        }
        comp = compare_cell(
            baseline_eps=[base], candidate_eps=[cand], task_public=[task],
            quality_margin_tasks=0, speedup_threshold_pct=0.0,
        )
        self.assertNotIn("workload_timing", comp["metrics"])
        self.assertNotIn("decision_workload_delta_pct", comp["metrics"])
        self.assertEqual(comp["metrics"]["decision_cost_delta_pct"], -50.0)
        self.assertEqual(comp["verdict"], "ACCEPT (SPEEDUP)")

    def test_canonical_session_inventory_and_episode_associations(self):
        def set_session(field, value):
            def mutate(receipt):
                receipt["cells"]["dedicated"]["sessions"]["baseline"][0][field] = value
            return mutate

        mutations = {
            "missing_sessions": lambda r: r["cells"]["dedicated"].pop("sessions"),
            "sessions_missing_variant": lambda r: r["cells"]["dedicated"]["sessions"].pop(
                "candidate"
            ),
            "sessions_extra_variant": lambda r: r["cells"]["dedicated"]["sessions"].__setitem__(
                "other", []
            ),
            "candidate_session_missing": lambda r: r["cells"]["dedicated"]["sessions"][
                "candidate"
            ].clear(),
            "candidate_round_duplicated": lambda r: r["cells"]["dedicated"]["sessions"][
                "candidate"
            ].append(copy.deepcopy(r["cells"]["dedicated"]["sessions"]["candidate"][0])),
            "session_id": set_session("session_id", "dedicated-round1-baseline"),
            "variant": set_session("variant", "candidate"),
            "surface": set_session("surface", "run"),
            "round": set_session("round", 1),
            "round_bool": set_session("round", True),
            "task_ids": set_session("task_ids", ["other-task"]),
            "episode_session_id": lambda r: r["cells"]["dedicated"]["episodes"]["candidate"][0].__setitem__(
                "session_id", "dedicated-round1-candidate"
            ),
            "both_episodes_wrong_session": lambda r: [
                r["cells"]["dedicated"]["episodes"][variant][0].__setitem__(
                    "session_id", None
                )
                for variant in ("baseline", "candidate")
            ],
        }
        for label, mutate in mutations.items():
            receipt = _receipt("decode")
            mutate(receipt)
            with self.subTest(label=label):
                errors = receipt_schema_errors(receipt)
                self.assertTrue(errors, (label, errors))

    def test_canonical_sessions_require_startup_and_warmup_evidence(self):
        self.assertEqual(WARMUP_TIMEOUT_S, 60)
        self.assertEqual(CANONICAL_STARTUP_CAP_S, 240)

        def mutate_warmup(update):
            def mutate(receipt):
                receipt["cells"]["dedicated"]["sessions"]["baseline"][0]["warmup"].update(update)
            return mutate

        def set_session_field(**fields):
            def mutate(receipt):
                receipt["cells"]["dedicated"]["sessions"]["baseline"][0].update(fields)
            return mutate

        def status_error(receipt):
            error = {"category": "serve_warmup", "message": "warmup failed"}
            session = receipt["cells"]["dedicated"]["sessions"]["baseline"][0]
            session["warmup"].update({"status": "error", "error": error})
            session["error"] = error

        mutations = {
            "warmup_missing_key": lambda r: r["cells"]["dedicated"]["sessions"]["baseline"][
                0
            ].pop("warmup"),
            "warmup_null_after_startup": set_session_field(warmup=None),
            "warmup_not_object": set_session_field(warmup=[]),
            "warmup_extra_key": mutate_warmup({"extra": 1}),
            "warmup_missing_error_key": lambda r: r["cells"]["dedicated"]["sessions"][
                "baseline"
            ][0]["warmup"].pop("error"),
            "warmup_timeout_over_cap": mutate_warmup({"timeout_s": 61}),
            "warmup_timeout_zero": mutate_warmup({"timeout_s": 0}),
            "warmup_timeout_bool": mutate_warmup({"timeout_s": True}),
            "warmup_timeout_nonfinite": mutate_warmup({"timeout_s": float("nan")}),
            "warmup_elapsed_over_timeout": mutate_warmup({"elapsed_ms": 61000.0}),
            "warmup_elapsed_zero": mutate_warmup({"elapsed_ms": 0.0}),
            "warmup_elapsed_bool": mutate_warmup({"elapsed_ms": True}),
            "warmup_status_invalid": mutate_warmup({"status": "forged"}),
            "warmup_ok_with_error": mutate_warmup({"error": {"category": "serve_warmup"}}),
            "warmup_failed_without_error": mutate_warmup({"status": "timeout"}),
            "warmup_failed_for_resolved_episode": status_error,
            "startup_missing_key": lambda r: r["cells"]["dedicated"]["sessions"]["baseline"][
                0
            ].pop("startup_ms"),
            "startup_zero": set_session_field(startup_ms=0.0),
            "startup_bool": set_session_field(startup_ms=True),
            "startup_nonfinite": set_session_field(startup_ms=float("nan")),
            "startup_over_manifest_cap": set_session_field(startup_ms=60001.0),
            "startup_null_without_error": set_session_field(startup_ms=None, error=None),
            "startup_null_still_has_warmup": set_session_field(
                startup_ms=None,
                error={"category": "serve_start_timeout", "message": "timed out"},
            ),
        }
        for label, mutate in mutations.items():
            receipt = _receipt("decode")
            mutate(receipt)
            with self.subTest(label=label):
                errors = receipt_schema_errors(receipt)
                self.assertTrue(
                    any("warmup" in error or "startup_ms" in error for error in errors),
                    (label, errors),
                )

        receipt = _receipt("decode")
        receipt["manifest"]["policy"]["server_startup_timeout_s"] = 300
        receipt["provenance"]["policy"]["server_startup_timeout_s"] = 300.0
        receipt["cells"]["dedicated"]["sessions"]["baseline"][0]["startup_ms"] = 240001.0
        errors = receipt_schema_errors(receipt)
        self.assertTrue(
            any("capped manifest startup timeout" in error for error in errors), errors
        )
        receipt = _receipt("decode")
        receipt["manifest"]["policy"]["server_startup_timeout_s"] = 300
        receipt["provenance"]["policy"]["server_startup_timeout_s"] = 300.0
        receipt["cells"]["dedicated"]["sessions"]["baseline"][0]["startup_ms"] = 239000.0
        self.assertEqual(receipt_schema_errors(receipt), [])

    def test_canonical_preparation_issues_reject_failed_serve_preparation(self):
        episodes = [
            {"task_id": "a", "error": {"category": "serve_preparation", "message": "x"}},
            {"task_id": "b", "error": {"category": "serve_warmup", "message": "x"}},
            {"task_id": "c", "error": {"category": "serve_start_timeout", "message": "x"}},
            {"task_id": "d", "error": {"category": "serve_start", "message": "x"}},
            {"task_id": "e", "error": {"category": "timeout", "message": "x"}},
            {"task_id": "f", "error": None},
        ]
        self.assertEqual(
            canonical_preparation_issues(episodes),
            [
                "a failed serve preparation",
                "b failed serve preparation",
                "c failed serve preparation",
                "d failed serve preparation",
            ],
        )
        task0 = _timed_task("task-0", "decode", 42)
        task1 = _timed_task("task-1", "decode", 43)
        baseline = [
            _timed_episode(task0, "baseline", 200.0, 50.0, 150.0),
            _timed_episode(
                task1, "baseline", None, None, None, resolved=False,
                error={"category": "serve_preparation", "message": "warmup failed"},
            ),
        ]
        candidate = [
            _timed_episode(task0, "candidate", 200.0, 50.0, 150.0),
            _timed_episode(
                task1, "candidate", None, None, None, resolved=False,
                error={"category": "serve_warmup", "message": "warmup failed"},
            ),
        ]
        neutral = compare_cell(
            baseline_eps=baseline, candidate_eps=candidate, task_public=[task0, task1],
            quality_margin_tasks=0, speedup_threshold_pct=0.0,
        )
        self.assertEqual(neutral["verdict"], "ACCEPT (NEUTRAL)")
        rejected = compare_cell(
            baseline_eps=baseline, candidate_eps=candidate, task_public=[task0, task1],
            quality_margin_tasks=0, speedup_threshold_pct=0.0,
            pairing_issues=canonical_preparation_issues(baseline + candidate),
        )
        self.assertEqual(rejected["verdict"], "REJECT (CONTRACT_MISMATCH)")
        self.assertIn("task-1 failed serve preparation", rejected["reasons"])

        receipt = _receipt("decode")
        cell = receipt["cells"]["dedicated"]
        failed = cell["episodes"]["candidate"][0]
        failed.update({
            "status": "error",
            "error": {"category": "serve_preparation", "message": "warmup failed"},
            "elapsed_ms": None,
            "resolved": False,
            "oracle": {
                "evaluated": False,
                "passed": False,
                "failed_check_count": None,
                "failed_checks": [],
                "reason": "no valid artifact",
            },
        })
        tampered_errors = receipt_schema_errors(receipt)
        self.assertTrue(
            any("comparison does not match recomputation" in error for error in tampered_errors),
            tampered_errors,
        )
        self.assertTrue(any("preparation outcome contradicts episode" in error for error in tampered_errors))
        session = cell["sessions"]["candidate"][0]
        error = {"category": "timeout", "message": "warmup failed"}
        session["error"] = error
        session["warmup"].update({"status": "error", "error": error, "elapsed_ms": 60000.25})
        recomputed = compare_cell(
            baseline_eps=cell["episodes"]["baseline"],
            candidate_eps=cell["episodes"]["candidate"],
            task_public=receipt["suite"]["tasks"],
            quality_margin_tasks=0,
            speedup_threshold_pct=0.0,
            pairing_issues=canonical_preparation_issues(
                cell["episodes"]["baseline"] + cell["episodes"]["candidate"]
            ),
        )
        self.assertEqual(recomputed["verdict"], "REJECT (CONTRACT_MISMATCH)")
        self.assertIn(
            f"{failed['task_id']} failed serve preparation", recomputed["reasons"]
        )
        cell["comparison"] = recomputed
        overall = overall_verdict({"dedicated": recomputed})
        receipt["overall"] = overall
        receipt["verdict"] = overall["verdict"]
        receipt["status"] = "fail"
        self.assertEqual(receipt_schema_errors(receipt), [])

    def test_canonical_manifest_mutations_rejected_through_receipt(self):
        for label, mutate in (
            ("surface", lambda r: r["manifest"].__setitem__("surface", "run")),
            ("margin", lambda r: r["manifest"]["policy"].__setitem__("quality_margin_tasks", 1)),
            ("stop", lambda r: r["manifest"]["sampling"].__setitem__("stop", ["STOP"])),
            ("families", lambda r: r["manifest"]["suite"].__setitem__("families", ["prefill"])),
        ):
            receipt = _receipt("decode")
            mutate(receipt)
            with self.subTest(label=label):
                errors = receipt_schema_errors(receipt)
                self.assertTrue(any("manifest snapshot invalid" in error for error in errors), errors)

    def test_compare_cell_rejects_pooled_task_families(self):
        receipt = _receipt("decode")
        cells = receipt["cells"]["dedicated"]
        tasks = [
            {"id": "a", "family": "decode", "request_seed": 42},
            {"id": "b", "family": "pi_html", "request_seed": 43},
        ]
        baseline = [
            {"task_id": "a", "seed": 42, "resolved": True, "elapsed_ms": 10.0},
            {"task_id": "b", "seed": 43, "resolved": True, "elapsed_ms": 10.0},
        ]
        candidate = copy.deepcopy(baseline)
        comp = compare_cell(
            baseline_eps=baseline,
            candidate_eps=candidate,
            task_public=tasks,
            quality_margin_tasks=0,
            speedup_threshold_pct=0.0,
        )
        self.assertEqual(comp["verdict"], "REJECT (CONTRACT_MISMATCH)")
        self.assertTrue(any("pooled across types" in reason for reason in comp["reasons"]))
        self.assertTrue(cells["comparison"]["verdict"].startswith("ACCEPT"))


if __name__ == "__main__":
    unittest.main()
