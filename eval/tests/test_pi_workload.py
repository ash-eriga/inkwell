"""Tests for the pi_html workload fixture and its browser oracle."""

from __future__ import annotations

import json
import re
import unittest

from evaluator_fixtures import EVAL_DIR  # noqa: F401  (sets sys.path)
from inkwell_eval import oracle
from inkwell_eval.pi_workload import (
    FAMILY,
    WORKSPACE_FILE,
    extract_artifact,
    make_case,
    workspace_files,
)
from inkwell_eval.tasks import generate_task, generate_tasks


class PiWorkloadFixtureTests(unittest.TestCase):
    def test_make_case_is_wired_deterministic_and_workspace_ready(self):
        a = make_case(3, 12345)
        b = make_case(3, 12345)
        c = generate_task(1234, 2, family="pi_html")
        d = generate_task(1234, 2, family="pi_html")
        self.assertEqual(a.family, "pi_html")
        self.assertEqual(a.family, FAMILY)
        self.assertEqual(a.id, b.id)
        self.assertEqual(a.prompt, b.prompt)
        self.assertEqual(a.broken_html, b.broken_html)
        self.assertEqual(a.reference_html, b.reference_html)
        self.assertEqual(a.spec, b.spec)
        self.assertEqual(a.prompt_sha256(), b.prompt_sha256())
        self.assertEqual(c.prompt, d.prompt)
        self.assertEqual(c.broken_html, d.broken_html)
        mixed = generate_tasks(77, 2, families=["pi_html"])
        self.assertEqual([task.family for task in mixed], ["pi_html", "pi_html"])
        self.assertEqual(workspace_files(a), {WORKSPACE_FILE: a.broken_html})
        self.assertEqual(extract_artifact({WORKSPACE_FILE: a.reference_html}), a.reference_html)
        self.assertEqual(extract_artifact({}), "")
        public = a.public_dict()
        self.assertNotIn("reference_html", public)
        self.assertNotIn("spec", public)

    def test_seed_variation_covers_markup_prices_selectors_and_initial_state(self):
        pages = set()
        initial_plans = set()
        initial_qtys = set()
        prices = set()
        sites = set()
        selector_classes = set()
        wrong_selector_classes = set()
        for seed in range(12):
            task = make_case(seed, 1000 + seed)
            pages.add(task.broken_html)
            spec = task.spec
            initial_plans.add(spec["initial_plan"])
            initial_qtys.add(spec["initial_qty"])
            prices.add(tuple(plan["price"] for plan in spec["plans"]))
            sites.add(re.search(r"<h1 id=\"site-title\">([^<]+)</h1>", task.broken_html).group(1))
            selector_classes.add(spec["selector_class"])
            wrong_selector_classes.add(spec["wrong_selector_class"])
            self.assertNotEqual(spec["selector_class"], spec["wrong_selector_class"])
            self.assertNotIn("plan", {spec["selector_class"], spec["wrong_selector_class"]})
            self.assertEqual({plan["plan"] for plan in spec["plans"]}, {"starter", "studio", "pro"})
            self.assertNotEqual(spec["initial_plan"], spec["target_plan"])
            self.assertNotIn(spec["keyboard_plan"], {spec["initial_plan"], spec["target_plan"]})
            self.assertNotEqual(spec["initial_qty"], spec["target_qty"])
            self.assertNotEqual(spec["target_qty"], spec["keyboard_qty"])
            for plan in spec["plans"]:
                self.assertGreater(plan["price"], 0)
                self.assertTrue(plan["label"].strip())
        self.assertGreater(len(pages), 10)
        self.assertGreater(len(initial_plans), 1)
        self.assertGreater(len(initial_qtys), 1)
        self.assertGreater(len(prices), 1)
        self.assertGreater(len(sites), 1)
        self.assertGreater(len(selector_classes), 6)
        self.assertGreater(len(wrong_selector_classes), 6)

    def test_canonical_bug_is_one_line_wrong_selector_near_top(self):
        task = make_case(0, 20261216)
        spec = task.spec
        correct = spec["selector_class"]
        wrong = spec["wrong_selector_class"]
        self.assertEqual(spec["button_selector"], f".{correct}")
        self.assertEqual(spec["broken_button_selector"], f".{wrong}")
        broken_lines = task.broken_html.splitlines()
        reference_lines = task.reference_html.splitlines()
        self.assertEqual(len(broken_lines), len(reference_lines))
        diff_indices = [
            index for index, (left, right) in enumerate(zip(broken_lines, reference_lines))
            if left != right
        ]
        self.assertEqual(len(diff_indices), 1)
        diff_index = diff_indices[0]
        self.assertLess(diff_index, 15)
        self.assertIn(f'querySelectorAll(".{wrong}")', broken_lines[diff_index])
        self.assertIn(f'querySelectorAll(".{correct}")', reference_lines[diff_index])
        top15 = "\n".join(broken_lines[:15])
        self.assertIn(f'querySelectorAll(".{wrong}")', top15)
        self.assertIn(f".{correct}[aria-pressed='true']", top15)
        self.assertEqual(task.broken_html.count(f'querySelectorAll(".{wrong}")'), 1)
        self.assertNotIn(f'querySelectorAll(".{wrong}")', task.reference_html)
        self.assertEqual(task.broken_html.count(f'class="{correct}"'), 3)
        self.assertIn(f".{correct}{{", task.broken_html)
        self.assertIn(f".{correct}[aria-pressed='true']", task.broken_html)
        self.assertNotIn(f".{wrong}{{", task.broken_html)
        self.assertNotIn(".plans", task.broken_html)
        self.assertNotIn('".plan"', task.broken_html)
        self.assertEqual([v["name"] for v in spec["viewports"]], ["desktop", "mobile"])
        self.assertTrue(spec["preserve_selectors"])
        self.assertEqual(spec["workspace_file"], WORKSPACE_FILE)
        expected = spec["expected"]["initial"]
        plan = next(p for p in spec["plans"] if p["plan"] == spec["initial_plan"])
        self.assertEqual(expected["total"], f"${plan['price'] * spec['initial_qty']}/mo")
        self.assertEqual(expected["detail"], f"{spec['initial_qty']} seats - {plan['label']}")

    def test_prompt_points_to_workspace_read_limit_and_never_leaks_private_fields(self):
        task = make_case(5, 987654)
        correct = task.spec["selector_class"]
        wrong = task.spec["wrong_selector_class"]
        self.assertIn(task.request, task.prompt)
        self.assertIn("index.html", task.prompt)
        self.assertIn("read", task.prompt)
        self.assertIn("limit: 15", task.prompt)
        self.assertIn("edit", task.prompt)
        self.assertIn("READ", task.prompt.upper())
        self.assertNotIn(task.reference_html, task.prompt)
        self.assertNotIn(task.broken_html, task.prompt)
        self.assertNotIn(f".{correct}", task.prompt)
        self.assertNotIn(f".{wrong}", task.prompt)
        self.assertNotIn("querySelectorAll", task.prompt)
        self.assertNotIn(".plans", task.prompt)
        self.assertNotIn("preserve_selectors", task.prompt)
        self.assertNotIn(task.id, task.prompt)
        self.assertNotIn('"plans"', task.prompt)


def _browser_skip_reason(exc: oracle.OracleError) -> str | None:
    message = str(exc)
    markers = (
        "node executable not found",
        "could not load Playwright",
        "Executable doesn't exist",
        "browserType.launch",
        "Failed to launch",
    )
    return message if any(marker in message for marker in markers) else None


def _static_script(expected: dict[str, str]) -> str:
    total = json.dumps(expected["total"])
    detail = json.dumps(expected["detail"])
    return (
        "<script>\n"
        "window.addEventListener(\"DOMContentLoaded\", function () {\n"
        f"  document.getElementById(\"quote-total\").textContent = {total};\n"
        f"  document.getElementById(\"quote-detail\").textContent = {detail};\n"
        "});\n"
        "</script>"
    )


def _mutants(task) -> dict[str, str]:
    reference = task.reference_html
    correct = task.spec["selector_class"]
    malformed = reference.replace(
        "</script>", "\nconst = ;\n</script>", 1
    )
    wrong_active_selector = reference.replace(
        f".{correct}[aria-pressed='true']", f".{correct}.active", 1
    )
    hardcoded = re.sub(
        r"<script>.*?</script>",
        lambda _: _static_script(task.spec["expected"]["initial"]),
        reference,
        count=1,
        flags=re.S,
    )
    layout_changed = reference.replace(
        '<h1 id="site-title">', '<h1 id="site-title">Changed ', 1
    )
    overflow = reference.replace(
        "</body>", '<div style="width:2400px;height:8px"></div></body>', 1
    )
    return {
        "malformed": malformed,
        "wrong_active_selector": wrong_active_selector,
        "hardcoded": hardcoded,
        "layout_changed": layout_changed,
        "overflow": overflow,
    }


class PiWorkloadBrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tasks = []
        seen_classes = set()
        seed = 4100
        while len(tasks) < 3 and seed < 4200:
            candidate = make_case(len(tasks), seed)
            if candidate.spec["selector_class"] not in seen_classes:
                seen_classes.add(candidate.spec["selector_class"])
                tasks.append(candidate)
            seed += 1
        if len(tasks) < 3:
            raise AssertionError("could not generate three tasks with distinct selectors")
        cls.tasks = tasks
        cls.qualifications = {}
        try:
            for task in cls.tasks:
                cls.qualifications[task.id] = oracle.qualify_task(task)
        except oracle.OracleError as exc:
            reason = _browser_skip_reason(exc)
            if reason is not None:
                raise unittest.SkipTest(f"browser oracle unavailable: {reason}") from exc
            raise

    def test_reference_qualifies_and_nulls_fail_in_both_viewports(self):
        for task in self.tasks:
            with self.subTest(task=task.id):
                qualification = self.qualifications[task.id]
                self.assertTrue(qualification["qualified"], qualification)
                self.assertTrue(qualification["reference"]["passed"])
                self.assertEqual(qualification["reference"]["failed_check_count"], 0)
                self.assertGreater(qualification["reference"]["check_count"], 40)
                self.assertFalse(qualification["null_page"]["passed"])
                self.assertGreater(qualification["null_page"]["failed_check_count"], 5)
                self.assertFalse(qualification["null_empty"]["passed"])
                self.assertEqual(qualification["null_empty"]["error"], "empty_html")
                self.assertEqual(qualification["viewports"], ["desktop", "mobile"])
                self.assertEqual(
                    qualification["oracle_driver_sha256"], oracle.driver_sha256()
                )

    def test_broken_page_keeps_initial_render_but_fails_plan_interactions(self):
        task = self.tasks[0]
        results = oracle.evaluate(task, [
            {"label": "reference", "html": task.reference_html},
            {"label": "broken", "html": task.broken_html},
        ])
        reference, broken = results
        self.assertTrue(reference["passed"], reference["failed_checks"])
        self.assertFalse(broken["passed"])
        failed_names = {check["name"] for check in broken["failed_checks"]}
        failed_viewports = {check["viewport"] for check in broken["failed_checks"]}
        self.assertEqual(failed_viewports, {"desktop", "mobile"})
        for name in (
            "click_target:aria_pressed",
            "click_target:total_text",
            "click_target:detail_text",
            "change_qty:total_text",
            "keyboard_plan:aria_pressed",
            "final_qty:total_text",
        ):
            self.assertIn(name, failed_names)
        self.assertFalse(any(name.startswith("initial:") for name in failed_names))
        self.assertFalse(any(name.startswith("layout:") for name in failed_names))

    def test_mutants_are_rejected_through_the_real_browser(self):
        task = self.tasks[1]
        candidates = [{"label": "reference", "html": task.reference_html}]
        for label, html in _mutants(task).items():
            candidates.append({"label": label, "html": html})
        results = {row["label"]: row for row in oracle.evaluate(task, candidates)}
        self.assertTrue(results["reference"]["passed"], results["reference"]["failed_checks"])
        for label in ("malformed", "wrong_active_selector", "hardcoded", "layout_changed", "overflow"):
            with self.subTest(mutant=label):
                row = results[label]
                self.assertFalse(row["passed"], f"{label} unexpectedly passed")
                self.assertTrue(row["failed_checks"], f"{label} produced no failed checks")
                viewports = {check["viewport"] for check in row["failed_checks"]}
                self.assertTrue({"desktop", "mobile"} <= viewports, viewports)
        hardcoded_names = {check["name"] for check in results["hardcoded"]["failed_checks"]}
        for name in (
            "click_target:aria_pressed",
            "change_qty:total_text",
            "keyboard_plan:aria_pressed",
            "final_qty:total_text",
        ):
            self.assertIn(name, hardcoded_names)
        layout_names = {check["name"] for check in results["layout_changed"]["failed_checks"]}
        self.assertIn("layout:#site-title", layout_names)
        self.assertIn("layout:#site-header", layout_names)
        overflow_names = {check["name"] for check in results["overflow"]["failed_checks"]}
        self.assertIn("layout:no_horizontal_overflow", overflow_names)
        malformed_names = {check["name"] for check in results["malformed"]["failed_checks"]}
        self.assertIn("page_errors_empty", malformed_names)

    def test_focused_edit_allows_alternate_spelling_but_rejects_collateral_changes(self):
        task = self.tasks[0]
        selector = task.spec["button_selector"]
        alternate = task.reference_html.replace(
            f'querySelectorAll("{selector}")', f"querySelectorAll('{selector}')", 1,
        )
        self.assertNotEqual(alternate, task.reference_html)
        collateral = task.reference_html.replace("</body>", "<!-- unrelated -->\n</body>", 1)
        alternate_result, collateral_result = oracle.evaluate(task, [
            {"label": "alternate", "html": alternate},
            {"label": "collateral", "html": collateral},
        ])
        self.assertTrue(alternate_result["passed"], alternate_result["failed_checks"])
        self.assertFalse(collateral_result["passed"])
        self.assertEqual(
            [check["name"] for check in collateral_result["failed_checks"]],
            ["focused_selector_edit"],
        )

    def test_cross_seed_prior_fixed_patches_are_rejected(self):
        first, second = self.tasks[0], self.tasks[1]
        first_correct = first.spec["selector_class"]
        first_wrong = first.spec["wrong_selector_class"]
        second_wrong = second.spec["wrong_selector_class"]
        self.assertNotEqual(first_correct, second.spec["selector_class"])
        self.assertNotEqual(first_wrong, second_wrong)

        # A fixed selector line learned from the first seed inserted into the
        # second seed's page: the literal class no longer matches its buttons.
        first_fixed_line = next(
            line for line in first.reference_html.splitlines()
            if line.strip().startswith("const buttons = document.querySelectorAll")
        )
        second_broken_lines = second.broken_html.splitlines()
        second_selector_index = next(
            index for index, line in enumerate(second_broken_lines)
            if line.strip().startswith("const buttons = document.querySelectorAll")
        )
        self.assertIn(f'querySelectorAll(".{second_wrong}")', second_broken_lines[second_selector_index])
        cross_seed_lines = list(second_broken_lines)
        cross_seed_lines[second_selector_index] = first_fixed_line
        prior_fixed_line = "\n".join(cross_seed_lines)
        self.assertNotEqual(prior_fixed_line, second.broken_html)
        self.assertIn(f'querySelectorAll(".{first_correct}")', prior_fixed_line)

        # A literal wrong->correct class edit learned from the prior seed.
        prior_literal_patch = second.broken_html.replace(
            f'querySelectorAll(".{first_wrong}")',
            f'querySelectorAll(".{first_correct}")',
        )
        # The old hardcoded ".plans" -> ".plan" patch must do nothing.
        old_shortcut = second.broken_html.replace(
            'querySelectorAll(".plans")', 'querySelectorAll(".plan")'
        )
        self.assertEqual(old_shortcut, second.broken_html)
        self.assertNotIn('".plans"', second.broken_html)

        results = {
            row["label"]: row for row in oracle.evaluate(second, [
                {"label": "reference", "html": second.reference_html},
                {"label": "prior_fixed_line", "html": prior_fixed_line},
                {"label": "prior_literal_patch", "html": prior_literal_patch},
                {"label": "old_hardcoded_patch", "html": old_shortcut},
                {"label": "broken", "html": second.broken_html},
            ])
        }
        self.assertTrue(results["reference"]["passed"], results["reference"]["failed_checks"])
        for label in ("prior_fixed_line", "prior_literal_patch", "old_hardcoded_patch", "broken"):
            with self.subTest(candidate=label):
                row = results[label]
                self.assertFalse(row["passed"], f"{label} unexpectedly passed")
                failed_names = {check["name"] for check in row["failed_checks"]}
                failed_viewports = {check["viewport"] for check in row["failed_checks"]}
                self.assertEqual(failed_viewports, {"desktop", "mobile"})
                self.assertIn("click_target:aria_pressed", failed_names)
                self.assertIn("change_qty:total_text", failed_names)


if __name__ == "__main__":
    unittest.main()
