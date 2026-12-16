"""Tests for the isolated Python code-generation workload."""

from __future__ import annotations

import dataclasses
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from evaluator_fixtures import EVAL_DIR  # noqa: F401  (inserts EVAL_DIR on sys.path)
from inkwell_eval import code_workload, oracle
from inkwell_eval.code_workload import PROBE_NAMES, CodeCase, make_case
from inkwell_eval.tasks import generate_task


def _check_map(result: dict) -> dict[str, dict]:
    return {check["name"]: check for check in result["checks"]}


def _mutants(reference: str) -> dict[str, str]:
    return {
        "sort_ascending": reference.replace(
            'key=lambda route: (-route["priority"], route["path"])',
            'key=lambda route: (route["priority"], route["path"])',
        ),
        "backend_case": reference.replace(
            "backend = backend_text.lower()", "backend = backend_text"
        ),
        "duplicate": reference.replace(
            '        if path in routes:\n'
            '            raise ValueError(f"line {number}: duplicate path")\n',
            "",
        ),
        "priority_range": reference.replace(
            '        if priority > MAX_PRIORITY:\n'
            '            raise ValueError(f"line {number}: priority out of range")\n',
            "",
        ),
        "comment": reference.replace(
            'line = raw_line.split("#", 1)[0].strip()',
            "line = raw_line.strip()",
        ),
        "strict_priority": reference.replace(
            "        if PRIORITY.fullmatch(priority_text) is None:\n"
            '            raise ValueError(f"line {number}: invalid priority")\n',
            "",
        ),
        "priority_type": reference.replace(
            '"priority": priority', '"priority": str(priority)'
        ),
    }


class CodeCaseApiTests(unittest.TestCase):
    def test_public_fields_determinism_and_frozen(self):
        a = make_case(11)
        b = make_case(11)
        c = make_case(12)
        self.assertIsInstance(a, CodeCase)
        self.assertTrue(dataclasses.is_dataclass(a))
        self.assertEqual(
            [field.name for field in dataclasses.fields(a)][:2],
            ["prompt", "reference"],
        )
        self.assertIsInstance(a.prompt, str)
        self.assertIsInstance(a.reference, str)
        self.assertIsInstance(a.probes, dict)
        self.assertTrue(callable(a.evaluate))
        self.assertEqual(a.prompt, b.prompt)
        self.assertEqual(a.reference, b.reference)
        self.assertEqual(a.probes, b.probes)
        self.assertEqual(a.evaluate(a.reference), b.evaluate(a.reference))
        self.assertNotEqual(a.prompt, c.prompt)
        self.assertNotEqual(a.reference, c.reference)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            a.prompt = "changed"  # type: ignore[misc]

    def test_invalid_seed_rejected(self):
        for seed in ("1", 1.5, None, True, False, [1]):
            with self.assertRaises(TypeError):
                make_case(seed)  # type: ignore[arg-type]

    def test_case_fresh_across_seeds(self):
        cases = [make_case(seed) for seed in range(16)]
        self.assertGreater(len({case.prompt for case in cases}), 10)
        self.assertGreater(len({case.reference for case in cases}), 1)
        self.assertGreater(
            len({case._spec["cases"][3]["input"] for case in cases}), 10
        )
        self.assertEqual(
            {case._spec["function"] for case in cases}, {"parse_routes"}
        )

    def test_evaluate_contract_shape_on_pass_and_fail(self):
        case = make_case(5)
        for answer in (case.reference, "", "not an answer", "```python\npass\n```"):
            result = case.evaluate(answer)
            self.assertEqual(set(result), {"passed", "checks", "failed_checks"})
            self.assertIsInstance(result["passed"], bool)
            self.assertIsInstance(result["checks"], list)
            self.assertIsInstance(result["failed_checks"], list)
            self.assertTrue(result["checks"])
            names = []
            for check in result["checks"]:
                self.assertEqual(set(check), {"name", "detail", "passed"})
                self.assertIsInstance(check["name"], str)
                self.assertIsInstance(check["detail"], str)
                self.assertIsInstance(check["passed"], bool)
                names.append(check["name"])
            self.assertEqual(len(names), len(set(names)))
            expected_failed = [
                check for check in result["checks"] if not check["passed"]
            ]
            self.assertEqual(result["failed_checks"], expected_failed)
            self.assertEqual(result["passed"], not expected_failed)
        self.assertGreaterEqual(len(case.evaluate(case.reference)["checks"]), 15)

    def test_non_string_answers_fail_without_raising(self):
        case = make_case(9)
        for answer in (None, 123, b"bytes", ["list"], {"a": 1}):
            result = case.evaluate(answer)  # type: ignore[arg-type]
            self.assertFalse(result["passed"])
            self.assertTrue(result["failed_checks"])
            self.assertIn("format", _check_map(result))


class CodePromptAndReferenceTests(unittest.TestCase):
    def test_prompt_is_short_specific_and_does_not_leak_private_spec(self):
        for seed in range(30):
            case = make_case(seed)
            prompt = case.prompt
            for marker in (
                "parse_routes", "ValueError", "path", "backend", "priority",
                "[0-9]+", "'///' becomes '/'", "duplicate normalized path",
            ):
                self.assertIn(marker, prompt)
            self.assertNotIn(case.reference, prompt)
            self.assertNotIn("def parse_routes", prompt)
            self.assertNotIn("MAX_PRIORITY", prompt)
            self.assertNotIn("SEPARATORS", prompt)
            for hidden in case._spec["cases"]:
                self.assertNotIn(hidden["name"], prompt)
                if hidden["expected_ok"] and hidden["expected"]:
                    self.assertNotIn(
                        json.dumps(hidden["expected"], ensure_ascii=False), prompt
                    )
            if "|" in case._spec["separators"]:
                self.assertIn("'|'", prompt)
            else:
                self.assertIn("comma or semicolon", prompt)
                self.assertNotIn("|", prompt.split("Example input:")[0])

    def test_prompt_example_is_valid_and_seed_specific(self):
        examples = set()
        for seed in range(12):
            case = make_case(seed)
            prompt = case.prompt
            example = prompt.split("Example input:\n", 1)[1].strip()
            parsed = code_workload._oracle_parse(case._spec, example)
            self.assertGreaterEqual(len(parsed), 2)
            self.assertTrue(all(set(row) == {"path", "backend", "priority"} for row in parsed))
            examples.add(example)
        self.assertGreater(len(examples), 4)

    def test_reference_qualifies_with_natural_size(self):
        references = set()
        for seed in range(12):
            case = make_case(seed)
            result = case.evaluate(case.reference)
            self.assertTrue(result["passed"], result["failed_checks"])
            self.assertGreaterEqual(len(result["checks"]), 15)
            self.assertIn("def parse_routes(text):", case.reference)
            self.assertGreaterEqual(len(case.reference), 1200)
            self.assertLessEqual(len(case.reference), 2000)
            self.assertGreaterEqual(len(case.reference.split()), 100)
            self.assertLessEqual(len(case.reference.split()), 180)
            references.add(case.reference)
        self.assertGreater(len(references), 1)

    def test_hidden_cases_cover_valid_and_invalid_behavior(self):
        case = make_case(3)
        names = {row["name"] for row in case._spec["cases"]}
        for required in (
            "empty_input", "comments_only", "basic_records", "normalization",
            "priority_order_and_ties", "duplicate_normalized_path",
            "missing_field", "extra_field", "empty_field", "priority_text",
            "priority_decimal", "priority_signed", "priority_out_of_range",
            "bad_backend_character", "bad_path_whitespace",
        ):
            self.assertIn(required, names)
        valid = [row for row in case._spec["cases"] if row["expected_ok"]]
        invalid = [row for row in case._spec["cases"] if not row["expected_ok"]]
        self.assertGreaterEqual(len(valid), 8)
        self.assertGreaterEqual(len(invalid), 8)
        self.assertTrue(all("expected" in row for row in case._spec["cases"]))

    def test_expected_answers_stay_in_parent_not_in_candidate_payload(self):
        case = make_case(7)
        captured: list[bytes] = []
        real_run = code_workload._run_sandbox

        def recording_run(source: str, payload: bytes):
            captured.append(payload)
            return real_run(source, payload)

        with patch.object(code_workload, "_run_sandbox", recording_run):
            result = case.evaluate(case.reference)
        self.assertTrue(result["passed"], result["failed_checks"])
        self.assertEqual(len(captured), 1)
        encoded = captured[0].decode("utf-8")
        document = json.loads(encoded)
        self.assertEqual(set(document), {"protocol", "function", "cases"})
        self.assertNotIn("expected", document)
        for hidden in document["cases"]:
            self.assertEqual(set(hidden), {"id", "input"})
        for row in case._spec["cases"]:
            self.assertNotIn(json.dumps(row["expected"], ensure_ascii=False), encoded)
        self.assertNotIn("def parse_routes", encoded)
        self.assertNotIn(case.reference, encoded)

    def test_answer_format_accepts_bare_and_one_python_fence(self):
        case = make_case(1)
        reference = case.reference
        accepted = (
            reference,
            reference.rstrip("\n"),
            "\n\n" + reference + "\n\n",
            "```python\n" + reference + "```",
            "```py\n" + reference + "```\n",
            "```python3\n" + reference + "```\n",
            "```Python\n" + reference + "```\n",
            "```\n" + reference + "\n```\n",
            "  ```python\n" + reference + "```  ",
        )
        for answer in accepted:
            result = case.evaluate(answer)
            self.assertTrue(result["passed"], (answer[:40], result["failed_checks"]))
        rejected = (
            "",
            "   \n",
            "Here is the code:\n" + reference,
            reference + "\nHere is the code.",
            "```js\n" + reference + "```",
            "```python\n" + reference + "\n```\n```python\npass\n```",
            "```python\n" + reference + "```\nprint('extra')",
            "```python\n" + reference,
            "```python\n```",
            "def parse_routes(text):\n",
        )
        for answer in rejected:
            result = case.evaluate(answer)
            self.assertFalse(result["passed"], answer[:60])
            self.assertTrue(result["failed_checks"])

    def test_required_probes_are_rejected(self):
        for seed in range(6):
            case = make_case(seed)
            self.assertEqual(set(case.probes), set(PROBE_NAMES))
            self.assertEqual(case.probes["prompt_echo"], case.prompt)
            self.assertLess(
                len(case.probes["truncated_reference"]), len(case.reference)
            )
            self.assertEqual(
                case.probes["truncated_reference"],
                case.reference[: len(case.reference) // 2],
            )
            for name in ("stub", "buggy"):
                compile(case.probes[name], f"<{name}>", "exec")
            for name, source in case.probes.items():
                self.assertIsInstance(source, str)
                self.assertTrue(source)
                result = case.evaluate(source)
                self.assertFalse(result["passed"], (seed, name))
                self.assertTrue(result["failed_checks"], (seed, name))
            stub = _check_map(case.evaluate(case.probes["stub"]))
            buggy = _check_map(case.evaluate(case.probes["buggy"]))
            self.assertNotIn("format", stub)
            self.assertNotIn("syntax", stub)
            self.assertNotIn("format", buggy)
            self.assertNotIn("syntax", buggy)
            self.assertTrue(any(not check["passed"] for check in buggy.values()))
            self.assertTrue(any(check["passed"] for check in buggy.values()))
            echo = _check_map(case.evaluate(case.probes["prompt_echo"]))
            self.assertTrue(set(echo) & {"format", "syntax"})

    def test_semantic_mutants_and_other_seed_references_are_rejected(self):
        case = make_case(0)
        mutants = _mutants(case.reference)
        for name, source in mutants.items():
            self.assertNotEqual(source, case.reference, name)
            result = case.evaluate(source)
            self.assertFalse(result["passed"], name)
            self.assertTrue(result["failed_checks"], name)
        other = next(
            make_case(seed)
            for seed in range(1, 40)
            if make_case(seed)._spec["max_priority"] != case._spec["max_priority"]
            or make_case(seed)._spec["separators"] != case._spec["separators"]
        )
        self.assertFalse(case.evaluate(other.reference)["passed"])
        self.assertFalse(other.evaluate(case.reference)["passed"])


class CodeSandboxTests(unittest.TestCase):
    def test_sandbox_hides_host_files_network_and_environment(self):
        with tempfile.TemporaryDirectory(prefix="inkwell-code-host-") as tmp:
            marker = Path(tmp) / "host-marker"
            marker.write_text("private host content", encoding="utf-8")
            absent = Path(tmp) / "should-not-be-written"
            case = make_case(2)
            guard = (
                "import os, socket\n"
                f"assert not os.path.exists({str(marker)!r})\n"
                f"assert not os.path.exists({str(absent)!r})\n"
                "assert not os.path.exists('/proc/1/root')\n"
                "assert 'INKWELL_CODE_SECRET' not in os.environ\n"
                "assert [name for _, name in socket.if_nameindex()] == ['lo']\n"
                "try:\n"
                f"    open({str(absent)!r}, 'w').write('x')\n"
                "except OSError:\n"
                "    pass\n"
                "else:\n"
                "    raise AssertionError('host path writable')\n"
            )
            candidate = guard + "\n" + case.reference
            with patch.dict(os.environ, {"INKWELL_CODE_SECRET": "do-not-leak"}):
                result = case.evaluate(candidate)
            self.assertTrue(result["passed"], result["failed_checks"])
            self.assertFalse(absent.exists())

    def test_sandbox_caps_timeout_output_and_memory(self):
        case = make_case(4)
        loop = "def parse_routes(text):\n    while True:\n        pass\n"
        with patch.object(code_workload, "WALL_TIMEOUT_S", 0.4):
            started = time.monotonic()
            result = case.evaluate(loop)
            elapsed = time.monotonic() - started
        self.assertFalse(result["passed"])
        self.assertLess(elapsed, 3.0)
        self.assertEqual(result["failed_checks"][0]["name"], "execute")
        self.assertEqual(result["failed_checks"][0]["detail"], "timeout")

        flood = (
            "def parse_routes(text):\n"
            f"    return ['x' * {code_workload.MAX_OUTPUT_BYTES + 1024}]\n"
        )
        started = time.monotonic()
        result = case.evaluate(flood)
        self.assertFalse(result["passed"])
        self.assertLess(time.monotonic() - started, 3.0)
        self.assertTrue(result["failed_checks"])

        memory = "def parse_routes(text):\n    return bytearray(1024**3)\n"
        started = time.monotonic()
        result = case.evaluate(memory)
        self.assertFalse(result["passed"])
        self.assertLess(time.monotonic() - started, 3.0)
        self.assertTrue(result["failed_checks"])

    def test_sandbox_command_is_pinned_and_minimal(self):
        with tempfile.TemporaryDirectory(prefix="inkwell-code-cmd-") as tmp:
            argv = code_workload._sandbox_command(Path(tmp))
        self.assertEqual(argv[0], "/usr/bin/bwrap")
        for flag in (
            "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
            "--cap-drop",
        ):
            self.assertIn(flag, argv)
        self.assertEqual(argv[argv.index("--cap-drop") + 1], "ALL")
        self.assertNotIn("--proc", argv)
        self.assertNotIn("--share-net", argv)
        for path in ("/usr", "/bin", "/lib", "/lib64", "/sbin"):
            if Path(path).exists():
                index = argv.index(path)
                self.assertEqual(argv[index - 1], "--ro-bind")
        sandbox_index = argv.index("/sandbox")
        self.assertEqual(argv[sandbox_index - 2], "--ro-bind")
        self.assertTrue(argv[sandbox_index - 1].startswith(tempfile.gettempdir()))
        command = argv[argv.index("--") + 1:]
        self.assertEqual(command[0], "/usr/bin/python3")
        for flag in ("-I", "-S", "-B"):
            self.assertIn(flag, command)
        self.assertIn("/sandbox/bridge.py", command)
        self.assertIn("/sandbox/candidate.py", command)


class CodeIntegrationTests(unittest.TestCase):
    def test_decode_task_uses_code_case_and_qualifies(self):
        task = generate_task(5151, 0, family="decode")
        self.assertEqual(task.family, "decode")
        self.assertIsInstance(task.text_case, CodeCase)
        self.assertEqual(task.prompt, task.text_case.prompt)
        qualification = oracle.qualify_task(task)
        self.assertTrue(qualification["qualified"], qualification)
        self.assertTrue(all(qualification["text_probes"].values()))
        self.assertEqual(
            set(qualification["text_probes"]),
            {"prompt_echo", "truncated_reference", "repetition", "stub", "buggy"},
        )


if __name__ == "__main__":
    unittest.main()
