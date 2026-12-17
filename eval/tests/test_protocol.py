"""Tests for strict artifact parsing and black-box run/serve surfaces."""

from __future__ import annotations

import os
import shutil
import unittest
from pathlib import Path

from evaluator_fixtures import (
    make_model, make_wrapper, reference_map, temp_dir, write_map,
)
from inkwell_eval.protocol import (
    ArtifactError, CellSpec, PolicySpec, RunSurface, SamplingSpec, ServeSurface,
    SurfaceError, _valid_pi_turn_stats, _valid_single_turn_stats, _valid_stats,
    parse_artifact,
)
from inkwell_eval.tasks import generate_task


def sampling(**overrides) -> SamplingSpec:
    values = dict(
        temperature=0.7, top_p=0.95, top_k=40, min_p=0.05,
        max_tokens=1024, seed_base=42, stop=(),
    )
    values.update(overrides)
    return SamplingSpec(**values)


def policy(**overrides) -> PolicySpec:
    values = dict(timeout_s=10.0, max_output_bytes=262144, server_startup_timeout_s=30.0)
    values.update(overrides)
    return PolicySpec(**values)


CELL = CellSpec(name="cell", profile="dedicated", ctx=4096, effort="none", kv_mode=None)


class ArtifactParserTests(unittest.TestCase):
    def test_accepts_complete_document_with_surrounding_whitespace(self):
        html = "<!DOCTYPE html>\n<html><body>ok</body></html>\n"
        parsed = parse_artifact(html, 1024)
        self.assertEqual(parsed, "<!DOCTYPE html>\n<html><body>ok</body></html>")

    def test_rejects_invalid_and_incomplete_artifacts(self):
        cases = [
            ("", "empty_response"),
            ("   \n\t ", "empty_response"),
            ("```html\n<!DOCTYPE html><html></html>\n```", "invalid_artifact"),
            ("Here is the page:\n<!DOCTYPE html><html></html>", "invalid_artifact"),
            ("<!DOCTYPE html><html><body>missing close", "incomplete_artifact"),
            ("<!DOCTYPE html><html></html> trailing words", "incomplete_artifact"),
            ("<!DOCTYPE html><html></html><!DOCTYPE html><html></html>", "invalid_artifact"),
            ("<html><body>no doctype</body></html>", "invalid_artifact"),
            ("<!DOCTYPE html><html>" + ("x" * 2000) + "</html>", "too_large"),
        ]
        for text, category in cases:
            with self.subTest(category=category, text=text[:30]):
                with self.assertRaises(ArtifactError) as ctx:
                    parse_artifact(text, 1024)
                self.assertEqual(ctx.exception.category, category)


class StrictStatsContractTests(unittest.TestCase):
    def _stats(self, **overrides):
        stats = {
            "schema": 1,
            "finish_reason": "stop",
            "prompt_tokens": 10,
            "prefilled_tokens": 10,
            "completion_tokens": 5,
            "prefill_ms": 1.0,
            "decode_ms": 1.0,
        }
        stats.update(overrides)
        return stats

    def test_accepts_legacy_absent_and_explicit_zero_cached_single_turn(self):
        legacy = self._stats()
        self.assertTrue(_valid_stats(legacy, 1024))
        self.assertTrue(_valid_single_turn_stats(legacy, 1024))
        explicit = self._stats(cached_prompt_tokens=0)
        self.assertTrue(_valid_stats(explicit, 1024))
        self.assertTrue(_valid_single_turn_stats(explicit, 1024))

    def test_rejects_cached_single_turn_and_bounds_pi_continuations(self):
        cached = self._stats(prefilled_tokens=4, cached_prompt_tokens=6)
        self.assertTrue(_valid_stats(cached, 1024))
        self.assertFalse(_valid_single_turn_stats(cached, 1024))
        self.assertFalse(
            _valid_pi_turn_stats(cached, 1024, turn_index=0, previous_prompt_tokens=None)
        )
        self.assertTrue(
            _valid_pi_turn_stats(cached, 1024, turn_index=1, previous_prompt_tokens=6)
        )
        self.assertFalse(
            _valid_pi_turn_stats(cached, 1024, turn_index=1, previous_prompt_tokens=5)
        )
        for previous in (None, True, 0, -1, "6", 6.0):
            with self.subTest(previous=previous):
                self.assertFalse(
                    _valid_pi_turn_stats(
                        cached, 1024, turn_index=1, previous_prompt_tokens=previous
                    )
                )

    def test_rejects_bad_types_sums_schema_and_unknown_fields(self):
        cases = {
            "cached_bool": self._stats(cached_prompt_tokens=True),
            "cached_float": self._stats(cached_prompt_tokens=0.0),
            "cached_string": self._stats(cached_prompt_tokens="0"),
            "cached_null": self._stats(cached_prompt_tokens=None),
            "cached_negative": self._stats(cached_prompt_tokens=-1),
            "cached_over_prompt": self._stats(prompt_tokens=10, prefilled_tokens=1,
                                              cached_prompt_tokens=10),
            "prefilled_bool": self._stats(prefilled_tokens=True),
            "prefilled_float": self._stats(prefilled_tokens=10.0),
            "prefilled_string": self._stats(prefilled_tokens="10"),
            "prefilled_null": self._stats(prefilled_tokens=None),
            "prefilled_negative": self._stats(prefilled_tokens=-1),
            "prefilled_short_legacy": self._stats(prefilled_tokens=9),
            "prefilled_over_prompt": self._stats(prefilled_tokens=11),
            "prompt_bool": self._stats(prompt_tokens=True),
            "prompt_float": self._stats(prompt_tokens=10.0),
            "prompt_string": self._stats(prompt_tokens="10"),
            "prompt_zero": self._stats(prompt_tokens=0, prefilled_tokens=0),
            "completion_bool": self._stats(completion_tokens=True),
            "completion_over_cap": self._stats(completion_tokens=1025),
            "schema_two": self._stats(schema=2),
            "finish_missing_type": self._stats(finish_reason=None),
            "prefill_ms_bool": self._stats(prefill_ms=True),
            "decode_ms_negative": self._stats(decode_ms=-1.0),
            "decode_ms_infinite": self._stats(decode_ms=float("inf")),
            "unknown_field": self._stats(extra=1),
        }
        for key in ("schema", "finish_reason", "prompt_tokens", "prefilled_tokens",
                    "completion_tokens", "prefill_ms", "decode_ms"):
            missing = self._stats()
            missing.pop(key)
            cases[f"missing_{key}"] = missing
        for label, stats in cases.items():
            with self.subTest(label=label):
                self.assertFalse(_valid_stats(stats, 1024))


class RunSurfaceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = temp_dir("inkwell-proto-run-")
        self.model = make_model(self.tmp)
        self.task = generate_task(555, 0, family="filter_state")
        self.map_path = write_map(
            self.tmp / "refmap.json",
            reference_map([self.task]),
        )
        self.work_root = self.tmp / "work"
        self.work_root.mkdir()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _surface(self, wrapper: Path, sampling_spec: SamplingSpec | None = None,
                 policy_spec: PolicySpec | None = None) -> RunSurface:
        return RunSurface(
            str(wrapper), str(self.model), sampling_spec or sampling(), CELL,
            policy_spec or policy(), self.work_root, {},
        )

    def test_run_uses_prompt_file_and_external_monotonic_time(self):
        arg_log = self.tmp / "args.log"
        env_log = self.tmp / "env.log"
        wrapper = make_wrapper(
            self.tmp, "inkwell_ok",
            {
                "FAKE_MAP_FILE": str(self.map_path),
                "FAKE_MODE": "map",
                "FAKE_DELAY_MS": "120",
                "FAKE_FORGE_STATS": "1",
                "FAKE_STREAM_CHUNK_SIZE": "256",
            },
            log_args=arg_log,
        )
        # Append environment capture before exec by rebuilding the wrapper.
        original = wrapper.read_text(encoding="utf-8")
        marker = original.index('printf "%s')
        env_lines = original[:marker] + f'env > "{env_log}"\n' + original[marker:]
        wrapper.write_text(env_lines, encoding="utf-8")
        os.environ["INKWELL_Q4_TEST_LEAK"] = "host-value"
        try:
            episode = self._surface(wrapper).run_episode("baseline", self.task, seed=17)
        finally:
            os.environ.pop("INKWELL_Q4_TEST_LEAK", None)
        self.assertEqual(episode.status, "ok")
        self.assertEqual(episode.artifact, self.task.reference_html.strip())
        self.assertEqual(episode.error, None)
        self.assertGreaterEqual(episode.elapsed_ms, 110.0)
        self.assertGreaterEqual(episode.ttft_visible_ms, 100.0)
        self.assertLessEqual(episode.ttft_visible_ms, episode.elapsed_ms + 1e-6)
        # Candidate-forged stats are recorded as untrusted diagnostics only.
        self.assertIsNotNone(episode.candidate_reported_stats)
        self.assertFalse(episode.candidate_reported_stats["trusted"])
        self.assertEqual(episode.candidate_reported_stats["completion_tokens"], 999)
        self.assertNotEqual(episode.elapsed_ms, 1.0)
        self.assertTrue(episode.stream_stats["self_reported_stats_present"])
        # --prompt-file delivery and public flags, no prompt text in argv.
        args = arg_log.read_text(encoding="utf-8").splitlines()
        self.assertIn("--prompt-file", args)
        self.assertIn("--no-stats", args)
        self.assertIn("--seed", args)
        self.assertIn("17", args)
        self.assertNotIn("-p", args)
        self.assertNotIn(self.task.prompt[:40], "\n".join(args))
        # No host INKWELL_* leaks into the candidate environment; HOME is isolated.
        env_lines = env_log.read_text(encoding="utf-8").splitlines()
        self.assertFalse(any(line.startswith("INKWELL_") for line in env_lines))
        home_line = next(line for line in env_lines if line.startswith("HOME="))
        self.assertNotEqual(home_line, f"HOME={Path.home()}")

    def test_run_error_modes_and_limits(self):
        cases = [
            ({"FAKE_MODE": "null"}, "empty_response", None),
            ({"FAKE_MODE": "truncated"}, "incomplete_artifact", None),
            ({"FAKE_MODE": "fenced"}, "invalid_artifact", None),
            ({"FAKE_MODE": "invalid"}, "invalid_artifact", None),
            ({"FAKE_MODE": "oversize", "FAKE_OVERSIZE_BYTES": "6000"}, "too_large", None),
            ({"FAKE_MODE": "map", "FAKE_EXIT_CODE": "3"}, "process_exit", None),
        ]
        for index, (env, category, _) in enumerate(cases):
            with self.subTest(category=category):
                full_env = {"FAKE_MAP_FILE": str(self.map_path), "FAKE_MODE": "map"}
                full_env.update(env)
                wrapper = make_wrapper(self.tmp, f"inkwell_mode_{index}", full_env)
                pol = policy(max_output_bytes=2048) if category == "too_large" else policy()
                episode = self._surface(
                    wrapper,
                    policy_spec=pol,
                ).run_episode("candidate", self.task, seed=3)
                self.assertEqual(episode.status, "error")
                self.assertEqual(episode.error["category"], category)
                if category == "process_exit":
                    self.assertEqual(episode.exit_code, 3)

    def test_run_timeout_is_external_and_includes_wall_time(self):
        wrapper = make_wrapper(
            self.tmp, "inkwell_slow",
            {
                "FAKE_MAP_FILE": str(self.map_path),
                "FAKE_MODE": "map",
                "FAKE_DELAY_MS": "3000",
            },
        )
        episode = self._surface(
            wrapper, policy_spec=policy(timeout_s=0.25),
        ).run_episode("candidate", self.task, seed=3)
        self.assertEqual(episode.status, "error")
        self.assertEqual(episode.error["category"], "timeout")
        self.assertGreaterEqual(episode.elapsed_ms, 240.0)
        self.assertLess(episode.elapsed_ms, 2500.0)

    def test_run_spawn_error_is_reported(self):
        surface = self._surface(self.tmp / "does-not-exist")
        episode = surface.run_episode("candidate", self.task, seed=3)
        self.assertEqual(episode.status, "error")
        self.assertEqual(episode.error["category"], "spawn_error")


class ServeSurfaceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = temp_dir("inkwell-proto-serve-")
        self.model = make_model(self.tmp)
        self.task = generate_task(777, 0, family="filter_state")
        self.map_path = write_map(self.tmp / "refmap.json", reference_map([self.task]))
        self.work_root = self.tmp / "work"
        self.work_root.mkdir()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _surface(self, wrapper: Path, policy_spec: PolicySpec | None = None) -> ServeSurface:
        return ServeSurface(
            str(wrapper), str(self.model), sampling(), CELL,
            policy_spec or policy(), self.work_root, {},
        )

    def test_serve_episode_streams_and_reports_external_timings(self):
        wrapper = make_wrapper(
            self.tmp, "inkwell_serve_ok",
            {
                "FAKE_MAP_FILE": str(self.map_path),
                "FAKE_MODE": "map",
                "FAKE_STARTUP_DELAY_MS": "200",
                "FAKE_DELAY_MS": "60",
                "FAKE_REASONING": "thinking about the filter",
                "FAKE_STREAM_CHUNK_SIZE": "10",
                "FAKE_USAGE_JSON": '{"prompt_tokens": 7, "completion_tokens": 999, "total_tokens": 1006}',
            },
        )
        surface = self._surface(wrapper)
        handle = surface.start("session-1")
        try:
            self.assertGreaterEqual(handle.startup_ms, 180.0)
            episode = surface.run_episode(handle, "baseline", self.task, seed=17)
        finally:
            surface.stop(handle)
        self.assertEqual(episode.status, "ok", episode.error)
        self.assertEqual(episode.artifact, self.task.reference_html.strip())
        self.assertGreaterEqual(episode.elapsed_ms, 50.0)
        # Startup is measured separately from the episode request.
        self.assertLess(episode.elapsed_ms, handle.startup_ms + 200.0)
        self.assertIsNotNone(episode.ttft_visible_ms)
        self.assertGreaterEqual(episode.ttft_visible_ms, 45.0)
        self.assertIsNotNone(episode.ttft_reasoning_ms)
        self.assertLessEqual(episode.ttft_reasoning_ms, episode.ttft_visible_ms + 50.0)
        expected_chunks = (len(self.task.reference_html) + 9) // 10
        self.assertEqual(episode.stream_stats["content_chunks"], expected_chunks)
        self.assertEqual(episode.stream_stats["reasoning_chunks"], 1)
        self.assertTrue(episode.stream_stats["chunks_are_not_tokens"])
        self.assertEqual(episode.usage_reported["completion_tokens"], 999)
        self.assertEqual(episode.finish_reason, "stop")

    def test_serve_http_error_artifact_errors_and_timeout(self):
        # Missing prompt -> 500 error payload.
        empty_map = write_map(self.tmp / "empty.json", {})
        wrapper = make_wrapper(
            self.tmp, "inkwell_serve_missing",
            {"FAKE_MAP_FILE": str(empty_map), "FAKE_MODE": "map"},
        )
        surface = self._surface(wrapper)
        handle = surface.start("session-missing")
        try:
            episode = surface.run_episode(handle, "candidate", self.task, seed=1)
        finally:
            surface.stop(handle)
        self.assertEqual(episode.status, "error")
        self.assertEqual(episode.error["category"], "http_error")
        self.assertEqual(episode.error["status"], 500)
        self.assertEqual(episode.error["code"], "missing_prompt")

        # Truncated artifact is rejected by the strict parser.
        trunc_map = write_map(
            self.tmp / "trunc.json",
            {self.task.prompt_sha256(): "<!DOCTYPE html><html><body>oops"},
        )
        wrapper_t = make_wrapper(
            self.tmp, "inkwell_serve_trunc",
            {"FAKE_MAP_FILE": str(trunc_map), "FAKE_MODE": "map"},
        )
        surface_t = self._surface(wrapper_t)
        handle_t = surface_t.start("session-trunc")
        try:
            episode_t = surface_t.run_episode(handle_t, "candidate", self.task, seed=1)
        finally:
            surface_t.stop(handle_t)
        self.assertEqual(episode_t.status, "error")
        self.assertEqual(episode_t.error["category"], "incomplete_artifact")

        # Timeout is enforced against wall time.
        wrapper_slow = make_wrapper(
            self.tmp, "inkwell_serve_slow",
            {"FAKE_MAP_FILE": str(self.map_path), "FAKE_MODE": "map", "FAKE_DELAY_MS": "3000"},
        )
        surface_slow = self._surface(wrapper_slow, policy_spec=policy(timeout_s=0.3))
        handle_slow = surface_slow.start("session-slow")
        try:
            episode_slow = surface_slow.run_episode(handle_slow, "candidate", self.task, seed=1)
        finally:
            surface_slow.stop(handle_slow)
        self.assertEqual(episode_slow.status, "error")
        self.assertEqual(episode_slow.error["category"], "timeout")
        self.assertGreaterEqual(episode_slow.elapsed_ms, 250.0)

    def test_serve_start_failures_are_explicit(self):
        wrapper = self.tmp / "inkwell_serve_fail"
        wrapper.write_text("#!/bin/sh\necho boom >&2\nexit 4\n", encoding="utf-8")
        wrapper.chmod(0o755)
        surface = self._surface(wrapper)
        with self.assertRaises(SurfaceError) as ctx:
            surface.start("session-fail")
        self.assertEqual(ctx.exception.category, "serve_exit")
        self.assertIn("boom", ctx.exception.message)

    def test_serve_chunk_count_is_not_a_token_metric(self):
        # One character per SSE chunk inflates chunk count; usage is forged and
        # both stay diagnostic-only while timing remains external.
        wrapper = make_wrapper(
            self.tmp, "inkwell_serve_chunks",
            {
                "FAKE_MAP_FILE": str(self.map_path),
                "FAKE_MODE": "map",
                "FAKE_STREAM_CHUNK_SIZE": "1",
                "FAKE_FORGE_STATS": "1",
            },
        )
        surface = self._surface(wrapper)
        handle = surface.start("session-chunks")
        try:
            episode = surface.run_episode(handle, "candidate", self.task, seed=1)
        finally:
            surface.stop(handle)
        self.assertEqual(episode.status, "ok")
        self.assertEqual(episode.stream_stats["content_chunks"], len(self.task.reference_html))
        self.assertGreater(episode.stream_stats["content_chunks"], 100)
        self.assertEqual(episode.usage_reported["completion_tokens"], 999)


if __name__ == "__main__":
    unittest.main()
