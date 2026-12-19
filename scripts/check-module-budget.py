#!/usr/bin/env python3
"""Limit tracked production Rust modules to 500 physical lines."""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
LIMIT = 500
PENDING_SPLIT_ALLOWLIST = []


def main():
    tracked = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "crates", "inkwell-cli/src"],
        cwd=ROOT,
    )
    failed = False
    for name in os.fsdecode(tracked).split("\0"):
        path = Path(name)
        if (
            path.suffix != ".rs"
            or path.name == "tests.rs"
            or {"tests", "examples"}.intersection(path.parts[:-1])
            or path.parts[:2] == ("crates", "inkwell-kv")
            or not (ROOT / path).exists()
        ):
            continue
        with (ROOT / path).open("rb") as source:
            count = sum(1 for _ in source)
        if count > LIMIT and name not in PENDING_SPLIT_ALLOWLIST:
            print(f"{name}: {count} lines (limit {LIMIT})", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
