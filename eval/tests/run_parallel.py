#!/usr/bin/env python3
"""Run the evaluator suite in parallel worker processes.

Runs exactly the tests that ``python3 -m unittest discover -s eval/tests`` finds,
each in its own interpreter, and fails unless every one of them reports a result.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
import unittest
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
# Modules whose tests are slow and share no costly fixture: one job per test, started first.
SPLIT_MODULES = ("test_evaluator", "test_trust", "test_tasks_oracle", "test_pi_agent")
_RAN = re.compile(r"^Ran (\d+) tests? in ", re.M)
_SKIPPED = re.compile(r"^(?:OK|FAILED) \(.*?skipped=(\d+)", re.M)


def test_ids(suite: unittest.TestSuite) -> list[str]:
    ids: list[str] = []
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            ids.extend(test_ids(item))
        else:
            ids.append(item.id())
    return ids


def discover() -> list[str]:
    loader = unittest.TestLoader()
    ids = test_ids(loader.discover(str(TESTS_DIR)))
    if loader.errors:
        raise SystemExit("\n".join(loader.errors))
    if not ids or len(ids) != len(set(ids)):
        raise SystemExit("test discovery found no tests, or duplicate test ids")
    return ids


def plan(ids: list[str]) -> list[list[str]]:
    """One job per test in SPLIT_MODULES; one job per module for the rest.

    test_pi_workload stays whole because its setUpClass runs the browser oracle.
    """
    slow = [[i] for name in SPLIT_MODULES for i in ids if i.split(".")[0] == name]
    rest: dict[str, list[str]] = {}
    for i in ids:
        if i.split(".")[0] not in SPLIT_MODULES:
            rest.setdefault(i.split(".")[0], []).append(i)
    whole = sorted(rest.values(), key=lambda job: not job[0].startswith("test_pi_workload."))
    return whole[:1] + slow + whole[1:]


def run(job: list[str]) -> tuple[list[str], bool, int, float, str]:
    start = time.monotonic()
    done = subprocess.run([sys.executable, "-B", "-m", "unittest", *job], cwd=TESTS_DIR,
                          stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace")
    ran = _RAN.search(done.stdout)
    skipped = _SKIPPED.search(done.stdout)
    # A worker that dies early, or loads fewer tests, must not count as a pass.
    ok = done.returncode == 0 and ran is not None and int(ran[1]) == len(job)
    return job, ok, int(skipped[1]) if skipped else 0, time.monotonic() - start, done.stdout


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-j", "--jobs", type=int, help="worker processes (default: EVAL_TEST_JOBS, or up to 4)",
                        default=int(os.environ.get("EVAL_TEST_JOBS") or min(4, os.cpu_count() or 1)))
    args = parser.parse_args()
    ids = discover()
    start = time.monotonic()
    failed: list[str] = []
    skipped = 0
    timings: list[tuple[float, str]] = []
    with ThreadPoolExecutor(max(1, args.jobs)) as pool:
        for future in as_completed([pool.submit(run, job) for job in plan(ids)]):
            job, ok, skips, seconds, output = future.result()
            skipped += skips
            timings.append((seconds, job[0] if len(job) == 1 else job[0].split(".")[0]))
            if not ok:
                failed.extend(job)
                print(f"FAILED {' '.join(job)}\n{output}", flush=True)
    for seconds, name in sorted(timings, reverse=True)[:5]:
        print(f"{seconds:6.1f}s {name}")
    verdict = "FAILED" if failed else "OK"
    print(f"Ran {len(ids)} tests in {time.monotonic() - start:.1f}s with {args.jobs} workers: "
          f"{verdict} (failed jobs cover {len(failed)} tests, skipped={skipped})")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
