"""Tests for the grounded prefill text workload."""

from __future__ import annotations

import dataclasses
import re
import unittest

from evaluator_fixtures import EVAL_DIR  # noqa: F401  (inserts EVAL_DIR on sys.path)
from inkwell_eval.text_workloads import KINDS, TextCase, make_case

PREFILL_SECTIONS = ("Early", "Middle", "Late")
PREFILL_HEADERS = ("EARLY RECORDS", "MIDDLE RECORDS", "LATE RECORDS")
PREFILL_CHECK_NAMES = {
    "non_empty",
    "format",
    "no_extra_ids",
    "extract:early",
    "extract:middle",
    "extract:late",
}


def _check_map(result: dict) -> dict[str, dict]:
    return {check["name"]: check for check in result["checks"]}


def _prefill_records(prompt: str) -> list[dict[str, str]]:
    section = ""
    records: list[dict[str, str]] = []
    for line in prompt.splitlines():
        if line in PREFILL_HEADERS:
            section = line.split()[0].capitalize()
            continue
        if line.startswith("CSE-"):
            fields = [part.strip() for part in line.split("|")]
            if len(fields) != 5:
                raise AssertionError(f"malformed record line: {line!r}")
            records.append({
                "section": section,
                "id": fields[0],
                "site": fields[1],
                "category": fields[2],
                "status": fields[3],
                "note": fields[4],
            })
    return records


def _prefill_questions(prompt: str) -> dict[str, tuple[str, str, str]]:
    questions: dict[str, tuple[str, str, str]] = {}
    pattern = re.compile(
        r"^- (Early|Middle|Late): Which case in (?:EARLY|MIDDLE|LATE) RECORDS has "
        r"site (.+?), category (.+?), and status (.+?)\?$"
    )
    for line in prompt.splitlines():
        match = pattern.match(line)
        if match:
            questions[match.group(1)] = (
                match.group(2), match.group(3), match.group(4)
            )
    return questions


class TextCaseApiTests(unittest.TestCase):
    def test_kinds_and_public_fields(self):
        self.assertEqual(set(KINDS), {"prefill"})
        for kind in KINDS:
            case = make_case(kind, 3)
            self.assertIsInstance(case, TextCase)
            self.assertTrue(dataclasses.is_dataclass(case))
            self.assertEqual(
                [f.name for f in dataclasses.fields(case)][:2],
                ["prompt", "reference"],
            )
            self.assertIsInstance(case.prompt, str)
            self.assertIsInstance(case.reference, str)
            self.assertTrue(callable(case.evaluate))
            with self.assertRaises(dataclasses.FrozenInstanceError):
                case.prompt = "changed"  # type: ignore[misc]

    def test_invalid_kind_and_seed_rejected(self):
        for kind in ("Decode", "DECODE", "decode", "other", "", None):
            with self.assertRaises(ValueError):
                make_case(kind, 1)  # type: ignore[arg-type]
        for seed in ("1", 1.5, None, True):
            with self.assertRaises(TypeError):
                make_case("prefill", seed)  # type: ignore[arg-type]

    def test_deterministic_same_seed_and_fresh_across_seeds(self):
        for kind in KINDS:
            a = make_case(kind, 41)
            b = make_case(kind, 41)
            c = make_case(kind, 42)
            self.assertEqual(a.prompt, b.prompt)
            self.assertEqual(a.reference, b.reference)
            self.assertEqual(a.evaluate(a.reference), b.evaluate(a.reference))
            self.assertNotEqual(a.prompt, c.prompt)
            self.assertNotEqual(a.reference, c.reference)

    def test_evaluate_contract_shape_on_pass_and_fail(self):
        for kind in KINDS:
            case = make_case(kind, 5)
            for answer in (case.reference, "", "not an answer"):
                result = case.evaluate(answer)
                self.assertEqual(set(result), {"passed", "checks", "failed_checks"})
                self.assertIsInstance(result["passed"], bool)
                self.assertIsInstance(result["checks"], list)
                self.assertIsInstance(result["failed_checks"], list)
                self.assertGreater(len(result["checks"]), 3)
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

    def test_non_string_answers_fail_without_raising(self):
        for kind in KINDS:
            case = make_case(kind, 9)
            for answer in (None, 123, b"bytes", ["list"], {"a": 1}):
                result = case.evaluate(answer)  # type: ignore[arg-type]
                self.assertFalse(result["passed"])
                self.assertIn("non_empty", _check_map(result))
                self.assertFalse(_check_map(result)["non_empty"]["passed"])


class PrefillWorkloadTests(unittest.TestCase):
    def test_prompt_structure_ids_and_grounding(self):
        for seed in range(20):
            case = make_case("prefill", seed)
            prompt = case.prompt
            positions = [prompt.index(header) for header in PREFILL_HEADERS]
            self.assertEqual(positions, sorted(positions))
            records = _prefill_records(prompt)
            self.assertEqual(len(records), 30)
            self.assertEqual({r["section"] for r in records}, set(PREFILL_SECTIONS))
            for section in PREFILL_SECTIONS:
                self.assertEqual(
                    sum(1 for r in records if r["section"] == section), 10
                )
            ids = [r["id"] for r in records]
            self.assertEqual(len(ids), len(set(ids)))
            self.assertTrue(all(re.fullmatch(r"CSE-[A-Z0-9]{4}", cid) for cid in ids))
            notes = [r["note"] for r in records]
            self.assertEqual(len(notes), len(set(notes)))
            observations = [
                note.split(" ", 2)[2].split(" during ", 1)[0] for note in notes
            ]
            self.assertEqual(len(observations), len(set(observations)))

            questions = _prefill_questions(prompt)
            self.assertEqual(set(questions), set(PREFILL_SECTIONS))
            expected = {}
            for section, (site, category, status) in questions.items():
                matches = [
                    r for r in records
                    if r["section"] == section
                    and r["site"] == site
                    and r["category"] == category
                    and r["status"] == status
                ]
                self.assertEqual(len(matches), 1, (seed, section, matches))
                expected[section] = matches[0]["id"]
            reference = dict(
                line.split(": ", 1) for line in case.reference.splitlines()
            )
            self.assertEqual(reference, expected)
            result = case.evaluate(case.reference)
            self.assertTrue(result["passed"], (seed, result["failed_checks"]))
            self.assertEqual({c["name"] for c in result["checks"]}, PREFILL_CHECK_NAMES)
            self.assertEqual(
                [c["name"] for c in result["checks"] if not c["passed"]], []
            )

    def test_prefill_variation_across_seeds(self):
        prompts, references, prompt_ids, question_targets = set(), set(), set(), set()
        for seed in range(20):
            case = make_case("prefill", seed)
            prompts.add(case.prompt)
            references.add(case.reference)
            records = _prefill_records(case.prompt)
            prompt_ids.add(tuple(r["id"] for r in records))
            question_targets.add(tuple(sorted(_prefill_questions(case.prompt).items())))
        self.assertEqual(len(prompts), 20)
        self.assertEqual(len(references), 20)
        self.assertEqual(len(prompt_ids), 20)
        self.assertGreaterEqual(len(question_targets), 19)

    def test_prefill_nulls_truncation_garbage_and_echo_rejected(self):
        case = make_case("prefill", 4)
        for answer in ("", "   \n", None, "nonsense"):
            result = case.evaluate(answer)  # type: ignore[arg-type]
            self.assertFalse(result["passed"])
        truncated = "\n".join(case.reference.splitlines()[:-1])
        result = case.evaluate(truncated)
        self.assertFalse(result["passed"])
        failed = _check_map(result)
        self.assertFalse(failed["format"]["passed"])
        self.assertFalse(failed["extract:late"]["passed"])
        garbage = "Early: zzzz\nMiddle: qqqq\nLate: xxxx"
        result = case.evaluate(garbage)
        self.assertFalse(result["passed"])
        self.assertFalse(_check_map(result)["extract:early"]["passed"])
        self.assertFalse(_check_map(result)["no_extra_ids"]["passed"])
        result = case.evaluate(case.prompt)
        self.assertFalse(result["passed"])
        checks = _check_map(result)
        self.assertFalse(checks["format"]["passed"])
        self.assertFalse(checks["no_extra_ids"]["passed"])

    def test_prefill_requires_an_affirmative_id_value(self):
        case = make_case("prefill", 23)
        self.assertTrue(case.evaluate("\n\n" + case.reference + "\n\n")["passed"])
        self.assertFalse(case.evaluate(case.reference.replace("Early: ", "Early: not ", 1))["passed"])

    def test_prefill_accepts_lowercase_labels(self):
        case = make_case("prefill", 15)
        lowered = "\n".join(
            line.split(": ", 1)[0].lower() + ": " + line.split(": ", 1)[1]
            for line in case.reference.splitlines()
        )
        result = case.evaluate(lowered)
        self.assertTrue(result["passed"], result)

    def test_prefill_distractors_swaps_and_extra_ids_rejected(self):
        for seed in (0, 3, 11):
            case = make_case("prefill", seed)
            records = _prefill_records(case.prompt)
            expected = dict(
                line.split(": ", 1) for line in case.reference.splitlines()
            )
            wrong_early = next(
                r["id"] for r in records
                if r["section"] == "Early" and r["id"] != expected["Early"]
            )
            replaced = (
                f"Early: {wrong_early}\n"
                f"Middle: {expected['Middle']}\n"
                f"Late: {expected['Late']}"
            )
            result = case.evaluate(replaced)
            self.assertFalse(result["passed"])
            failed = _check_map(result)
            self.assertFalse(failed["extract:early"]["passed"])
            self.assertFalse(failed["no_extra_ids"]["passed"])
            swapped = (
                f"Early: {expected['Early']}\n"
                f"Middle: {expected['Late']}\n"
                f"Late: {expected['Middle']}"
            )
            result = case.evaluate(swapped)
            self.assertFalse(result["passed"])
            self.assertFalse(_check_map(result)["extract:middle"]["passed"])
            self.assertFalse(_check_map(result)["extract:late"]["passed"])
            extra = (
                f"Early: {expected['Early']} {wrong_early}\n"
                f"Middle: {expected['Middle']}\n"
                f"Late: {expected['Late']}"
            )
            result = case.evaluate(extra)
            self.assertFalse(result["passed"])
            self.assertFalse(_check_map(result)["no_extra_ids"]["passed"])
            other = make_case("prefill", seed + 1)
            result = case.evaluate(other.reference)
            self.assertFalse(result["passed"])


if __name__ == "__main__":
    unittest.main()
