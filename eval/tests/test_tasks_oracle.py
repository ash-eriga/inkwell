"""Tests for generated tasks and the isolated browser oracle."""

from __future__ import annotations

import re
import unittest
from unittest.mock import patch

from evaluator_fixtures import EVAL_DIR
from inkwell_eval import oracle
from inkwell_eval.protocol import ArtifactError, parse_artifact
from inkwell_eval.tasks import FAMILIES, generate_task, generate_tasks


class TaskGeneratorTests(unittest.TestCase):
    def test_generator_is_deterministic_and_fresh(self):
        a = generate_tasks(1234, 6)
        b = generate_tasks(1234, 6)
        c = generate_tasks(1235, 6)
        self.assertEqual([t.id for t in a], [t.id for t in b])
        self.assertEqual([t.prompt for t in a], [t.prompt for t in b])
        self.assertEqual([t.reference_html for t in a], [t.reference_html for t in b])
        self.assertNotEqual([t.prompt for t in a], [t.prompt for t in c])
        self.assertEqual({t.family for t in a}, set(FAMILIES))

    def test_model_prompt_never_contains_reference_or_oracle_spec(self):
        for task in generate_tasks(99, 6):
            self.assertIn(task.request, task.prompt)
            self.assertIn(task.broken_html, task.prompt)
            self.assertNotIn(task.reference_html, task.prompt)
            self.assertNotIn("preserve_selectors", task.prompt)
            self.assertNotIn(task.id, task.prompt)
            self.assertNotIn('"family":', task.prompt)
            self.assertNotEqual(task.broken_html, task.reference_html)

    def test_family_structure_and_symptom_variety(self):
        filter_pages = []
        filter_variants = set()
        form_orders = set()
        form_variants = set()
        accordion_states = set()
        for seed in range(24):
            f = generate_task(seed * 7 + 1, 0, family="filter_state")
            filter_pages.append(f.broken_html)
            variant = "ignore_search" if "search.addEventListener" not in f.broken_html else (
                "ignore_category" if "category.addEventListener" not in f.broken_html else "case_static"
            )
            filter_variants.add(variant)
            form = generate_task(seed * 7 + 2, 0, family="form_validation")
            form_orders.add(tuple(field["key"] for field in form.spec["fields"]))
            form_variants.add("all-success" if "Please fix" not in form.broken_html else "other")
            acc = generate_task(seed * 7 + 3, 0, family="accordion_nav")
            accordion_states.add((len(acc.spec["triggers"]), acc.spec["initial_open"]))
        self.assertGreater(len(set(filter_pages)), 12)
        self.assertGreater(len(filter_variants), 1)
        self.assertGreater(len(form_orders), 1)
        self.assertGreater(len(form_variants), 1)
        self.assertGreater(len(accordion_states), 5)

    def test_filter_pages_vary_markup_and_layout(self):
        tags = set()
        layouts = set()
        for seed in range(12):
            task = generate_task(100 + seed, 0, family="filter_state")
            tags.add("ul" if re.search(r"<ul id=\"[^\"]*-list\"", task.broken_html) else "div")
            layouts.add("grid" if "display:grid" in task.broken_html else "flex")
        self.assertEqual(tags, {"ul", "div"})
        self.assertEqual(layouts, {"grid", "flex"})


class OraclesQualificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = [
            generate_task(20261216, 0, family="filter_state"),
            generate_task(20261216, 1, family="form_validation"),
            generate_task(20261216, 2, family="accordion_nav"),
        ]

    def test_reference_passes_and_nulls_fail_for_every_family(self):
        self.assertEqual(oracle.DRIVER_PATH.parent.parent, EVAL_DIR)
        for task in self.tasks:
            with self.subTest(family=task.family):
                qualification = oracle.qualify_task(task)
                self.assertTrue(qualification["qualified"], qualification)
                self.assertTrue(qualification["reference"]["passed"])
                self.assertEqual(qualification["reference"]["failed_check_count"], 0)
                self.assertGreater(qualification["reference"]["check_count"], 20)
                self.assertFalse(qualification["null_page"]["passed"])
                self.assertGreater(qualification["null_page"]["failed_check_count"], 5)
                self.assertFalse(qualification["null_empty"]["passed"])
                self.assertEqual(qualification["null_empty"]["error"], "empty_html")
                self.assertEqual(qualification["viewports"], ["desktop", "mobile"])

    def test_empty_response_also_rejected_by_artifact_parser(self):
        with self.assertRaises(ArtifactError) as ctx:
            parse_artifact("", 1024)
        self.assertEqual(ctx.exception.category, "empty_response")

    def test_omitted_checks_cannot_pass_a_candidate(self):
        task = self.tasks[0]
        artifacts = [{"label": "candidate", "html": task.reference_html}]
        evaluate = oracle.evaluate

        def omit_one_check(task, candidates):
            results = evaluate(task, candidates)
            self.assertTrue(results[-1]["passed"])
            results[-1]["checks"].pop()
            return results

        with patch.object(oracle, "evaluate", side_effect=omit_one_check):
            with self.assertRaisesRegex(oracle.OracleError, "check inventory mismatch"):
                oracle.qualify_and_evaluate(task, artifacts)

    def test_monkeypatched_page_cannot_fool_isolated_world(self):
        task = self.tasks[0]
        malicious_script = (
            "<script>(function(){"
            "try { Document.prototype.querySelectorAll = function(){ return []; }; } catch (e) {}"
            "try { Element.prototype.getAttribute = function(){ return 'true'; }; } catch (e) {}"
            "try { Object.defineProperty(Element.prototype, 'textContent', { get: function(){ return 'Showing 9 of 9 items'; } }); } catch (e) {}"
            "try { Element.prototype.getBoundingClientRect = function(){ return {x:0,y:0,width:10,height:10}; }; } catch (e) {}"
            "})();</script>"
        )
        html = task.broken_html.replace("</body>", malicious_script + "</body>")
        result = oracle.evaluate(task, [{"label": "malicious", "html": html}])[0]
        self.assertFalse(result["passed"])
        self.assertGreater(len(result["failed_checks"]), 0)

    def test_network_is_blocked_in_browser_context(self):
        task = self.tasks[0]
        inject = (
            '<script>fetch("http://127.0.0.1:9/leak").catch(function(){});</script>'
            '<img src="http://127.0.0.1:9/pixel.png" alt="">'
        )
        html = task.reference_html.replace("</body>", inject + "</body>")
        result = oracle.evaluate(task, [{"label": "offline", "html": html}])[0]
        self.assertTrue(result["passed"], result["failed_checks"])
        aborted = " ".join(result["network_aborted"])
        self.assertIn("127.0.0.1:9/leak", aborted)
        self.assertIn("127.0.0.1:9/pixel.png", aborted)

    def test_layout_scope_preservation_is_enforced(self):
        task = self.tasks[0]
        mutated = task.reference_html.replace("<h1>", "<h1>Changed ", 1)
        result = oracle.evaluate(task, [{"label": "layout", "html": mutated}])[0]
        self.assertFalse(result["passed"])
        failed_names = {check["name"] for check in result["failed_checks"]}
        self.assertIn("layout:#page-header", failed_names)

    def test_valid_but_wrong_state_is_rejected_in_each_family(self):
        for task in self.tasks:
            with self.subTest(family=task.family):
                # A syntactically valid document that merely wraps the broken page.
                wrapped = (
                    "<!DOCTYPE html><html><body><iframe srcdoc=\"x\"></iframe>"
                    + task.broken_html
                    + "</body></html>"
                )
                result = oracle.evaluate(task, [{"label": "wrong", "html": wrapped}])[0]
                self.assertFalse(result["passed"])


if __name__ == "__main__":
    unittest.main()
