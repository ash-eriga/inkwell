"""The diagnostic checkpoint digest cache must never outlive a change to the tree."""

from __future__ import annotations

import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import evaluator_fixtures  # noqa: F401  (puts eval/ on sys.path)
from inkwell_eval import runner, trust


class CheckpointCacheTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="inkwell-ckpt-cache-")
        self.addCleanup(tmp.cleanup)
        self.model, self.cache = Path(tmp.name) / "model", Path(tmp.name) / "cache"
        (self.model / "sub").mkdir(parents=True)
        (self.model / "a.safetensors").write_bytes(b"a" * 64)
        (self.model / "sub" / "b.json").write_bytes(b"b" * 64)

    def digest(self, later_s: int = 60, min_bytes: int = 1) -> tuple[str, str]:
        now = time.time_ns() + later_s * 1_000_000_000
        with mock.patch.object(trust.time, "time_ns", return_value=now):
            return trust.diagnostic_tree_sha256(self.model, self.cache, min_bytes)

    def test_unchanged_tree_is_hashed_once(self):
        expected = trust.tree_sha256(self.model)
        self.assertEqual(self.digest(), (expected, "content"))
        with mock.patch.object(trust, "tree_sha256", side_effect=AssertionError("hashed again")):
            self.assertEqual(self.digest(), (expected, "stat_cache"))

    def test_every_kind_of_change_rehashes(self):
        target = self.model / "a.safetensors"

        def same_size_and_mtime():
            info = target.stat()
            target.write_bytes(b"x" * 64)
            os.utime(target, ns=(info.st_atime_ns, info.st_mtime_ns))

        def replaced():
            other = self.model.parent / "other"
            other.write_bytes(b"y" * 64)
            os.replace(other, target)

        changes = {
            "same size, restored mtime": same_size_and_mtime,
            "atomic replace": replaced,
            "added file": lambda: (self.model / "new").write_bytes(b"n"),
            "rename": lambda: (self.model / "new").rename(self.model / "newer"),
            "removed file": lambda: (self.model / "newer").unlink(),
        }
        for name, change in changes.items():
            with self.subTest(name):
                self.digest()
                self.assertEqual(self.digest()[1], "stat_cache")
                time.sleep(0.02)  # let the filesystem clock tick
                change()
                self.assertEqual(self.digest(), (trust.tree_sha256(self.model), "content"))

    def test_recent_small_or_changing_trees_are_not_cached(self):
        self.digest(later_s=0)
        self.assertFalse(self.cache.exists())
        self.digest(min_bytes=1 << 20)
        self.assertFalse(self.cache.exists())
        real = trust.tree_sha256

        def edited_while_hashing(path):
            digest = real(path)
            (self.model / "late").write_bytes(b"late")
            return digest

        with mock.patch.object(trust, "tree_sha256", side_effect=edited_while_hashing):
            self.digest()
        self.assertFalse(self.cache.exists())

    def test_damaged_or_unwritable_cache_falls_back_to_hashing(self):
        expected = self.digest()[0]
        entry = next(self.cache.glob("*.json"))
        for text in ("", "[]", "{}", entry.read_text().replace(expected, "zz")):
            entry.write_text(text)
            self.assertEqual(self.digest(), (expected, "content"))
        blocker = self.model.parent / "file"
        blocker.write_text("")
        with mock.patch.object(trust.time, "time_ns", return_value=time.time_ns() + 60_000_000_000):
            self.assertEqual(trust.diagnostic_tree_sha256(self.model, blocker / "x", 1), (expected, "content"))

    def test_official_runs_never_use_the_cache(self):
        class Reached(Exception):
            pass

        run = mock.Mock(spec=runner.OfficialRun)
        run.configure_mock(surface_name="serve", families=("filter_state",), suite_seed=1, task_count=1,
                           baseline_expected_sha="0" * 64, checkpoint_expected_sha="0" * 64,
                           baseline_bin="b", candidate_bin="c", model=str(self.model))
        with mock.patch.object(runner, "_binary_provenance", return_value={"path": "x", "sha256": "0" * 64}), \
                mock.patch.object(runner, "validate_sandbox"), \
                mock.patch.object(runner, "diagnostic_tree_sha256", side_effect=AssertionError("cache used")), \
                mock.patch.object(runner, "tree_sha256", side_effect=Reached):
            with self.assertRaises(Reached):
                runner._execute(run)


if __name__ == "__main__":
    unittest.main()
