"""Runs the real scripts/verify-cpu.sh with stub tools to test SKIP_EVAL_TESTS."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[2]
FILES = (
    "crates/inkwell-core/src/lib.rs", "opt/ledger.md", "eval/evaluator.py",
    "eval/inkwell_eval/protocol.py", "eval/tests/fake_inkwell.py",
    "inkwell-cli/src/prepared/strict.rs", "inkwell-cli/src/server/sse.rs",
    "inkwell-cli/src/cmd/args.rs", "scripts/parse_receipt.py", "scripts/verify-gpu.sh",
    "docs/BENCHMARK_POLICY.md", ".github/workflows/cpu.yml", "Cargo.lock",
)
# Every tool succeeds. python3 also records its arguments, which shows whether
# the gate started the evaluator suite.
STUBS = {
    "cargo": "exit 0",
    "python3": 'printf "%s\\n" "$*" >> "$PYTHON_LOG"',
    "rustc": 'while [ "$1" != -o ]; do shift; done; printf "#!/bin/sh\\n" > "$2"; chmod +x "$2"',
}


class EvalScopeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="inkwell-eval-scope-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "repo"
        self.bin = Path(temp.name) / "bin"
        self.log = Path(temp.name) / "python.log"
        self.bin.mkdir()
        for name, body in STUBS.items():
            stub = self.bin / name
            stub.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
            stub.chmod(0o755)
        for name in FILES:
            self.write(name, "base\n")
        self.write("scripts/check-baseline-isa.sh", "exit 0\n")
        shutil.copy(REPO_DIR / "scripts" / "verify-cpu.sh", self.root / "scripts" / "verify-cpu.sh")
        self.git("init", "-q")
        self.commit()
        self.git("update-ref", "refs/remotes/origin/master", "HEAD")

    def write(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def git(self, *args):
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@localhost", "-c", "commit.gpgsign=false", *args],
            cwd=self.root, check=True, capture_output=True)

    def commit(self):
        self.git("add", "-A")
        self.git("commit", "-qm", "change")

    def suite_ran(self, mode="auto"):
        self.log.write_text("", encoding="utf-8")
        env = {**os.environ, "PATH": f"{self.bin}{os.pathsep}{os.environ['PATH']}", "PYTHON_LOG": str(self.log)}
        env.pop("SKIP_EVAL_TESTS", None)
        if mode is not None:
            env["SKIP_EVAL_TESTS"] = mode
        done = subprocess.run(["sh", "scripts/verify-cpu.sh"], cwd=self.root, env=env, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("CPU gate passed", done.stdout)
        ran = "unittest discover -s eval/tests" in self.log.read_text(encoding="utf-8")
        self.assertEqual("(skipped)" in done.stdout, not ran)
        return ran

    def test_auto_skips_only_for_engine_paths(self):
        self.assertFalse(self.suite_ran())
        for name in ("crates/inkwell-core/src/lib.rs", "opt/ledger.md"):
            self.write(name, "changed\n")
        self.write("crates/inkwell-core/src/new.rs", "new\n")
        self.assertFalse(self.suite_ran())
        self.commit()
        self.assertFalse(self.suite_ran())

    def test_auto_runs_for_every_other_path(self):
        for name in FILES:
            if name.startswith(("crates/", "opt/")):
                continue
            with self.subTest(name):
                self.write(name, "changed\n")
                self.assertTrue(self.suite_ran())
                self.git("checkout", "-q", "--", name)

    def test_auto_sees_changes_in_every_git_state(self):
        def staged():
            self.write("eval/evaluator.py", "changed\n")
            self.git("add", "-A")

        def committed():
            self.write("eval/evaluator.py", "changed\n")
            self.commit()

        def committed_under_engine_change():
            committed()
            self.write("crates/inkwell-core/src/lib.rs", "changed\n")
            self.commit()

        states = {
            "untracked": lambda: self.write("eval/tests/test_new.py", "new\n"),
            "staged": staged,
            "committed": committed,
            "older commit": committed_under_engine_change,
            "deleted": lambda: (self.root / "eval/tests/fake_inkwell.py").unlink(),
            "moved into crates": lambda: self.git("mv", "eval/evaluator.py", "crates/evaluator.py"),
            "non-ASCII name": lambda: self.write("eval/é.py", "new\n"),
            "lookalike prefix": lambda: self.write("crates-extra/x", "new\n"),
        }
        for name, change in states.items():
            with self.subTest(name):
                change()
                self.assertTrue(self.suite_ran())
                self.git("reset", "-q", "--hard", "refs/remotes/origin/master")
                self.git("clean", "-qfd")

    def test_auto_runs_without_a_usable_base(self):
        self.git("update-ref", "-d", "refs/remotes/origin/master")
        self.assertTrue(self.suite_ran())

    def test_default_and_unknown_values_run_the_suite(self):
        for mode in (None, "", "0", "AUTO", "yes"):
            with self.subTest(mode=mode):
                self.assertTrue(self.suite_ran(mode))
        self.assertFalse(self.suite_ran("1"))

    def test_ci_runs_the_full_suite_and_never_uses_auto(self):
        workflow = (REPO_DIR / ".github" / "workflows" / "cpu.yml").read_text(encoding="utf-8")
        self.assertIn("python3 -B -m unittest discover -s eval/tests", workflow)
        self.assertNotIn("auto", workflow)


if __name__ == "__main__":
    unittest.main()
