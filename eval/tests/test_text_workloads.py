"""Tests for grounded decode and prefill text workloads."""

from __future__ import annotations

import dataclasses
import math
import re
import unittest

from evaluator_fixtures import EVAL_DIR  # noqa: F401  (inserts EVAL_DIR on sys.path)
from inkwell_eval.text_workloads import (
    DECODE_WORDS_MAX,
    DECODE_WORDS_MIN,
    KINDS,
    TextCase,
    make_case,
)

DECODE_LABELS = ("SUMMARY", "IMPACT", "CAUSE", "NEXT STEP")
PREFILL_SECTIONS = ("Early", "Middle", "Late")
PREFILL_HEADERS = ("EARLY RECORDS", "MIDDLE RECORDS", "LATE RECORDS")


def _check_map(result: dict) -> dict[str, dict]:
    return {check["name"]: check for check in result["checks"]}


def _ref_sections(reference: str) -> dict[str, str]:
    sections: dict[str, str] = {}
    for line in reference.splitlines():
        label, content = line.split(": ", 1)
        sections[label] = content
    return sections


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
        self.assertEqual(set(KINDS), {"decode", "prefill"})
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
        for kind in ("Decode", "DECODE", "other", "", None):
            with self.assertRaises(ValueError):
                make_case(kind, 1)  # type: ignore[arg-type]
        for seed in ("1", 1.5, None, True):
            with self.assertRaises(TypeError):
                make_case("decode", seed)  # type: ignore[arg-type]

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


class DecodeWorkloadTests(unittest.TestCase):
    def test_references_pass_and_ground_required_facts_across_seeds(self):
        fact_counts = set()
        reference_word_counts = []
        for seed in range(60):
            case = make_case("decode", seed)
            result = case.evaluate(case.reference)
            self.assertTrue(result["passed"], (seed, result["failed_checks"]))
            self.assertEqual(result["failed_checks"], [])
            checks = _check_map(result)
            self.assertTrue(checks["word_count"]["passed"])
            words = len(case.reference.split())
            self.assertGreaterEqual(words, DECODE_WORDS_MIN)
            self.assertLessEqual(words, DECODE_WORDS_MAX)
            reference_word_counts.append(words)
            fact_checks = [c for c in result["checks"] if c["name"].startswith("fact:")]
            self.assertGreaterEqual(len(fact_checks), 5)
            self.assertLessEqual(len(fact_checks), 8)
            fact_counts.add(len(fact_checks))
            self.assertTrue(checks["structure"]["passed"])
            self.assertTrue(checks["distinct_sentences"]["passed"])
            self.assertTrue(checks["no_repetition"]["passed"])
            self.assertTrue(checks["not_echo"]["passed"])
            required = case._spec["required_facts"]
            self.assertEqual(len(required), len(fact_checks))
            self.assertIn("incident_id", {slot for slot, _ in required})
            values = [value for _, value in required]
            self.assertEqual(len(values), len(set(values)))
            for _, value in required:
                self.assertIn(value, case.prompt)
                self.assertIn(value, case.reference)
            digest = case.prompt.split("INCIDENT DIGEST:\n", 1)[1]
            self.assertGreater(len(digest.split()), DECODE_WORDS_MAX - 10)
            self.assertGreater(len(case.reference.split()), 0)
            self.assertNotEqual(case.reference, digest)
        self.assertEqual(fact_counts, {5, 6, 7, 8})
        self.assertLess(min(reference_word_counts), max(reference_word_counts))

    def test_prompts_references_and_fact_sets_vary_by_seed(self):
        prompts, references, slot_sets, facilities = set(), set(), set(), set()
        for seed in range(80):
            case = make_case("decode", seed)
            prompts.add(case.prompt)
            references.add(case.reference)
            required = case._spec["required_facts"]
            slot_sets.add(tuple(slot for slot, _ in required))
            facts = dict(required)
            if "facility" in facts:
                facilities.add(facts["facility"])
        self.assertGreater(len(prompts), 75)
        self.assertGreater(len(references), 75)
        self.assertGreater(len(slot_sets), 20)
        self.assertGreater(len(facilities), 6)

    def test_required_details_are_listed_in_prompt(self):
        case = make_case("decode", 12)
        for slot, value in case._spec["required_facts"]:
            self.assertIn(value, case.prompt)
        self.assertIn("between 110 and 140 words", case.prompt)
        for label in DECODE_LABELS:
            self.assertIn(f"{label}:", case.prompt)

    def test_accepts_case_variation_in_labels(self):
        case = make_case("decode", 21)
        lowered = "\n".join(
            line.replace(f"{label}:", f"{label.lower()}:", 1)
            for line, label in zip(case.reference.splitlines(), DECODE_LABELS)
        )
        self.assertTrue(case.evaluate(lowered)["passed"], case.evaluate(lowered))

    def test_null_empty_answers_fail(self):
        case = make_case("decode", 2)
        for answer in ("", "   \n\t ", None):
            result = case.evaluate(answer)  # type: ignore[arg-type]
            self.assertFalse(result["passed"])
            failed = _check_map(result)
            self.assertFalse(failed["non_empty"]["passed"])

    def test_echo_and_prompt_copy_rejected(self):
        for seed in (0, 4, 17):
            case = make_case("decode", seed)
            digest = case.prompt.split("INCIDENT DIGEST:\n", 1)[1]
            for echo in (case.prompt, digest):
                result = case.evaluate(echo)
                self.assertFalse(result["passed"])
                checks = _check_map(result)
                self.assertFalse(checks["not_echo"]["passed"])
            self.assertFalse(case.evaluate(case.prompt)["passed"])

    def test_truncated_references_rejected(self):
        for seed in (0, 8, 19):
            case = make_case("decode", seed)
            missing_section = "\n".join(case.reference.splitlines()[:-1])
            result = case.evaluate(missing_section)
            self.assertFalse(result["passed"])
            failed = _check_map(result)
            self.assertFalse(failed["structure"]["passed"])
            half = case.reference[: len(case.reference) // 2]
            result = case.evaluate(half)
            self.assertFalse(result["passed"])
            self.assertFalse(_check_map(result)["word_count"]["passed"])

    def test_garbage_rejected(self):
        case = make_case("decode", 6)
        vowel_free = "\n".join(
            f"{label}: " + " ".join(["zqxj"] * 26) for label in DECODE_LABELS
        )
        result = case.evaluate(vowel_free)
        self.assertFalse(result["passed"])
        self.assertFalse(_check_map(result)["readable_text"]["passed"])
        symbols = " ".join(["!@#$%^&*()"] * 120)
        result = case.evaluate(symbols)
        self.assertFalse(result["passed"])
        self.assertFalse(_check_map(result)["readable_text"]["passed"])
        self.assertFalse(_check_map(result)["structure"]["passed"])

    def test_repetition_rejected(self):
        for seed in (1, 10, 22):
            case = make_case("decode", seed)
            sections = _ref_sections(case.reference)
            sections["IMPACT"] = sections["IMPACT"] + " " + sections["IMPACT"]
            repeated = "\n".join(f"{label}: {sections[label]}" for label in DECODE_LABELS)
            result = case.evaluate(repeated)
            self.assertFalse(result["passed"])
            failed = _check_map(result)
            self.assertFalse(failed["distinct_sentences"]["passed"])
            self.assertFalse(failed["no_repetition"]["passed"])

    def test_distractor_and_other_seed_references_rejected(self):
        for seed in (0, 1, 7, 14, 31):
            case = make_case("decode", seed)
            other = make_case("decode", seed + 1)
            result = case.evaluate(other.reference)
            self.assertFalse(result["passed"])
            failed = _check_map(result)
            self.assertFalse(failed["fact:incident_id"]["passed"])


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
            self.assertTrue(all(len(obs.split()) >= 5 for obs in observations))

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
            self.assertEqual(
                [c["name"] for c in result["checks"] if not c["passed"]], []
            )

    def test_prompt_length_is_in_qwen_prefill_band(self):
        # The Qwen tokenizer averages about 4.3 characters per token on this
        # structured prose; all generated prompts sit near 1420-1480 tokens.
        for seed in range(12):
            case = make_case("prefill", seed)
            words = len(case.prompt.split())
            self.assertGreaterEqual(words, 1000)
            self.assertLessEqual(words, 1150)
            token_proxy = math.ceil(len(case.prompt) / 4.3)
            self.assertGreaterEqual(token_proxy, 1200)
            self.assertLessEqual(token_proxy, 1600)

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
        self.assertFalse(checks["short_response"]["passed"])
        self.assertFalse(checks["format"]["passed"])
        self.assertFalse(checks["not_echo"]["passed"])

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
