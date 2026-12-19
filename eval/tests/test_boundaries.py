import ast
import json
import sys
import unittest

from evaluator_fixtures import EVAL_DIR
from inkwell_eval.protocol import CellSpec, PolicySpec, RunSurface, SamplingSpec, ServeSurface


class BoundaryTests(unittest.TestCase):
    def test_evaluator_does_not_import_engine_or_test_fixtures(self):
        files = [EVAL_DIR / "evaluator.py", *sorted((EVAL_DIR / "inkwell_eval").glob("*.py"))]
        self.assertIn("protocol.py", {p.name for p in files})
        for path in files:
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Import):
                    modules = [name.name for name in node.names]
                elif isinstance(node, ast.ImportFrom) and not node.level:
                    modules = [node.module]
                elif isinstance(node, ast.ImportFrom):
                    self.assertEqual(node.level, 1, f"{path}:{node.lineno}")
                    if node.module is not None:
                        self.assertTrue((path.parent / (node.module + ".py")).is_file(),
                                        f"{path}:{node.lineno}: {node.module}")
                    continue
                else:
                    continue
                for module in modules:
                    self.assertIn(module.split(".")[0], sys.stdlib_module_names | {"inkwell_eval"}, f"{path}:{node.lineno}")

    def test_official_surfaces_expose_only_production_inputs(self):
        cell = CellSpec("desktop", "desktop", 4096, "none", None)
        sampling = SamplingSpec(0.7, 0.95, 40, 0.05, 128, 42)
        policy = PolicySpec(1, 1024, 2)
        run = RunSurface("/inkwell", "/checkpoint", sampling, cell, policy, EVAL_DIR, {}, True)
        serve = ServeSurface("/inkwell", "/checkpoint", sampling, cell, policy, EVAL_DIR, {}, True)
        args = run._args(EVAL_DIR / "prompt", 42)
        self.assertEqual(args, [
            "/inkwell", "run", "--model", "/checkpoint", "--ctx", "4096", "--effort", "none",
            "--profile", "desktop", "--prompt-file", str(EVAL_DIR / "prompt"),
            "--max-tokens", "128", "--seed", "42", "--no-stats", "--strict-eval",
        ])
        self.assertEqual(serve._args(), [
            "/inkwell", "serve", "--model", "/checkpoint", "--host", "127.0.0.1",
            "--port", "0", "--ctx", "4096", "--effort", "none", "--profile", "desktop",
            "--strict-eval",
        ])
        self.assertEqual(json.loads(serve._request_body("example", 42)), {
            "messages": [{"role": "user", "content": "example"}],
            "stream": True, "stream_options": {"include_usage": True}, "max_tokens": 128,
            "seed": 42,
        })
